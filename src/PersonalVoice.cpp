#include "PersonalVoice.h"
#include "PhraseNormalize.h"
#include <algorithm>
#include <cmath>
#include <complex>
#include <fstream>
#include <limits>
#include <numbers>
#include <numeric>
#include <stdexcept>
#include <nlohmann/json.hpp>
#include <Windows.h>

namespace VSC::PersonalVoice
{
    namespace
    {
        constexpr size_t Window = 512;
        constexpr size_t Hop = 320;
        constexpr float Infinity = std::numeric_limits<float>::infinity();
        constexpr float MaxDistance = 0.18f;

        // Log-spaced frequency bands, roughly 100 Hz to 7.5 kHz. Centering and
        // unit-normalizing log power removes overall microphone gain.
        Frame Spectrum(std::span<const float, Window> input)
        {
            static const auto window = [] {
                std::array<float, Window> w{};
                for (size_t i = 0; i < Window; ++i)
                    w[i] = 0.5f - 0.5f * std::cos(2 * std::numbers::pi_v<float> * i / (Window - 1));
                return w;
            }();
            std::array<std::complex<float>, Window> fft{};
            size_t reversed = 0;
            for (size_t i = 0; i < Window; ++i) {
                fft[reversed] = input[i] * window[i];
                size_t bit = Window / 2;
                while (bit && (reversed & bit)) { reversed ^= bit; bit >>= 1; }
                reversed ^= bit;
            }
            for (size_t width = 2; width <= Window; width *= 2) {
                const auto step = std::polar(1.f, -2 * std::numbers::pi_v<float> / width);
                for (size_t i = 0; i < Window; i += width) {
                    std::complex<float> weight(1.f);
                    for (size_t j = 0; j < width / 2; ++j, weight *= step) {
                        const auto even = fft[i + j];
                        const auto odd = weight * fft[i + j + width / 2];
                        fft[i + j] = even + odd;
                        fft[i + j + width / 2] = even - odd;
                    }
                }
            }
            constexpr int edges[]{3,5,7,10,13,17,22,28,35,44,55,69,87,110,140,182,240};
            Frame frame{};
            for (size_t b = 0; b < frame.size(); ++b) {
                float power = 0;
                for (int k = edges[b]; k < edges[b+1]; ++k) power += std::norm(fft[k]);
                frame[b] = std::log(1e-9f + power / (edges[b+1] - edges[b]));
            }
            const float mean = std::accumulate(frame.begin(), frame.end(), 0.f) / frame.size();
            for (auto& x : frame) x -= mean;
            const float norm = std::sqrt(std::inner_product(frame.begin(), frame.end(), frame.begin(), 1e-10f));
            for (auto& x : frame) x /= norm;
            return frame;
        }

        // Banded dynamic time warping. A modest speed difference is fine;
        // a missing half-phrase or prolonged noise should not look like a command.
        float Distance(const Example& a, const Example& b)
        {
            if (a.empty() || b.empty() || std::max(a.size(), b.size()) > 1.6 * std::min(a.size(), b.size()))
                return Infinity;
            std::vector<float> prev(b.size()+1, Infinity), row(prev);
            prev[0] = 0;
            for (size_t i = 1; i <= a.size(); ++i) {
                std::fill(row.begin(), row.end(), Infinity);
                const int center = static_cast<int>(i * b.size() / a.size());
                for (int j = std::max(1, center-8); j <= std::min(static_cast<int>(b.size()), center+8); ++j) {
                    const float cost = std::max(0.f, 1.f - std::inner_product(
                        a[i-1].begin(), a[i-1].end(), b[j-1].begin(), 0.f));
                    row[j] = std::min({prev[j-1] + 2*cost, row[j-1] + cost + 0.02f, prev[j] + cost + 0.02f});
                }
                row.swap(prev);
            }
            return prev.back() / static_cast<float>(a.size()+b.size());
        }

        nlohmann::json ReadJson(const std::filesystem::path& path)
        {
            if (std::filesystem::file_size(path) > 1024*1024) throw std::runtime_error("oversized voice profile");
            std::ifstream stream(path);
            return nlohmann::json::parse(stream);
        }
    }

    Example Features(std::span<const float> samples)
    {
        if (samples.size() < Window || samples.size() > MaxSamples) return {};
        std::vector<float> energy;
        for (size_t i = 0; i + Window <= samples.size(); i += Hop) {
            const auto s = samples.subspan(i, Window);
            energy.push_back(std::inner_product(s.begin(), s.end(), s.begin(), 0.f) / Window);
        }
        const float peak = *std::max_element(energy.begin(), energy.end());
        if (peak < 0.000025f) return {};
        const auto voiced = [peak](float x) { return x >= std::max(0.000004f, peak * 0.008f); };
        const auto first = std::find_if(energy.begin(), energy.end(), voiced);
        const auto end = std::find_if(energy.rbegin(), energy.rend(), voiced).base();
        if (end - first < 10 || end - first > 150) return {};
        Example result;
        for (auto i = first; i != end; ++i)
            result.push_back(Spectrum(samples.subspan((i-energy.begin())*Hop).first<Window>()));
        return result;
    }

    Command Calibrate(std::string phrase, Examples examples)
    {
        if (phrase.empty() || phrase.size() > 96) throw std::runtime_error("invalid command name");
        for (const auto& e : examples) {
            if (e.size() < 10 || e.size() > 150) throw std::runtime_error("sample too short or long");
            for (const auto& f : e) {
                const float norm = std::inner_product(f.begin(), f.end(), f.begin(), 0.f);
                if (!(norm > 0.9f && norm < 1.1f)) throw std::runtime_error("invalid spectral frame");
            }
        }
        const float worst = std::max({Distance(examples[0], examples[1]), Distance(examples[0], examples[2]),
                                      Distance(examples[1], examples[2])});
        if (worst > MaxDistance) throw std::runtime_error("samples too different; try again at normal speaking speed");
        return {std::move(phrase), std::move(examples), std::clamp(worst * 1.3f + 0.015f, 0.045f, MaxDistance)};
    }

    std::string Match(const Example& sample, const std::vector<Command>& commands)
    {
        const Command* winner = nullptr;
        float best = Infinity, second = Infinity;
        for (const auto& command : commands) {
            std::array<float, 3> d{};
            for (size_t i = 0; i < d.size(); ++i) d[i] = Distance(sample, command.examples[i]);
            std::sort(d.begin(), d.end()); // two training examples must agree
            if (d[1] < best) { second = best; best = d[1]; winner = &command; }
            else second = std::min(second, d[1]);
        }
        return winner && best <= winner->limit && second-best > 0.025f ? winner->phrase : "";
    }

    std::filesystem::path Directory()
    {
        wchar_t path[32768]{};
        const DWORD n = GetEnvironmentVariableW(L"LOCALAPPDATA", path, static_cast<DWORD>(std::size(path)));
        if (!n || n >= std::size(path)) throw std::runtime_error("LOCALAPPDATA unavailable");
        const std::filesystem::path local(path);
        const auto dir = local / L"SpeakUp-User" / L"PersonalVoice";
        const auto legacy = local / L"SpeakUp" / L"PersonalVoice";
        // Stock SpeakUp mirrors its DLL/model directory, pruning everything else
        // on startup. Keep training data safe even when users switch back to stock.
        if (!std::filesystem::exists(dir) && std::filesystem::is_directory(legacy)) {
            std::filesystem::create_directories(dir.parent_path());
            std::error_code ec;
            std::filesystem::rename(legacy, dir, ec);
            if (ec && !std::filesystem::is_directory(dir))
                throw std::filesystem::filesystem_error("moving personal profile", legacy, dir, ec);
        }
        return dir;
    }

    Profile Load(const std::filesystem::path& dir)
    {
        Profile profile;
        if (!std::filesystem::exists(dir)) return profile;
        const auto aliases = dir / "transcripts.json";
        if (std::filesystem::exists(aliases)) {
            auto mappings = ReadJson(aliases).get<std::unordered_map<std::string,std::string>>();
            for (const auto& [heard, target] : mappings)
                profile.aliases.emplace(NormalizePhrase(heard), NormalizePhrase(target));
        }
        for (const auto& file : std::filesystem::directory_iterator(dir)) {
            if (file.path().extension() != ".voice") continue;
            if (profile.commands.size() >= MaxCommands) throw std::runtime_error("too many trained commands");
            auto data = ReadJson(file.path());
            if (data.at("version") != 1) throw std::runtime_error("unsupported voice profile version");
            profile.commands.push_back(Calibrate(data.at("phrase").get<std::string>(), data.at("examples").get<Examples>()));
        }
        return profile;
    }

    void Save(const std::filesystem::path& dir, const Command& command)
    {
        std::filesystem::create_directories(dir);
        std::string name;
        constexpr char hex[] = "0123456789abcdef";
        for (unsigned char c : command.phrase) { name += hex[c >> 4]; name += hex[c & 15]; }
        const auto dest = dir / (name + ".voice");
        const auto temp = dir / (name + "." + std::to_string(GetCurrentProcessId()) + ".tmp");
        try {
            std::ofstream out;
            out.exceptions(std::ios::failbit | std::ios::badbit);
            out.open(temp);
            out << nlohmann::json{{"version",1},{"phrase",command.phrase},{"examples",command.examples}};
            out.close();
            if (!MoveFileExW(temp.c_str(), dest.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
                throw std::runtime_error("could not install trained command");
        } catch (...) {
            std::error_code ignored;
            std::filesystem::remove(temp, ignored);
            throw;
        }
    }
}
