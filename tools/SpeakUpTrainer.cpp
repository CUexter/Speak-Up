#include "MicCapture.h"
#include "PersonalVoice.h"
#include "PhraseNormalize.h"
#include "StreamingModel.h"
#include "TestRoster.h"
#include "FuzzyMatch.h"
#include <algorithm>
#include <condition_variable>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>

namespace voice = VSC::PersonalVoice;

namespace
{
    std::string Prompt(const std::string& text)
    {
        std::cout << text << std::flush;
        std::string line;
        if (!std::getline(std::cin, line)) throw std::runtime_error("training cancelled");
        return line;
    }

    std::vector<float> Capture()
    {
            std::mutex mutex;
            std::condition_variable ready;
            std::vector<float> samples;
            constexpr size_t count = 3 * 16000;
            samples.reserve(count);
            VSC::MicCapture mic([&](const char* pcm, int bytes) {
                std::lock_guard lock(mutex);
                const auto* s = reinterpret_cast<const int16_t*>(pcm);
                const size_t n = std::min(count - samples.size(), static_cast<size_t>(bytes)/2);
                for (size_t i = 0; i < n; ++i) samples.push_back(s[i] / 32768.f);
                if (samples.size() == count) ready.notify_one();
            });
            if (auto error = mic.Start(); !error.empty()) throw std::runtime_error(error);
            std::cout << "Speak now (3 seconds)... " << std::flush;
            {
                std::unique_lock lock(mutex);
                if (!ready.wait_for(lock, std::chrono::seconds(6), [&] { return samples.size() == count; }))
                    throw std::runtime_error("no complete sample from the default microphone");
            }
            mic.Stop();
            return samples;
    }

    voice::Example Record(const std::string& instruction)
    {
        for (;;) {
            Prompt(instruction + "\nPress Enter when ready. ");
            auto sample = voice::Features(Capture());
            if (!sample.empty()) { std::cout << "captured.\n"; return sample; }
            std::cout << "No clear short phrase. Try again.\n";
        }
    }

    std::vector<float> ReadWave(const char* path)
    {
        const auto dll = GetModuleHandleW(L"sherpa-onnx-c-api.dll");
        const auto read = reinterpret_cast<decltype(&SherpaOnnxReadWave)>(GetProcAddress(dll, "SherpaOnnxReadWave"));
        const auto release = reinterpret_cast<decltype(&SherpaOnnxFreeWave)>(GetProcAddress(dll, "SherpaOnnxFreeWave"));
        if (!read || !release) throw std::runtime_error("this Sherpa DLL does not support WAV input");
        const std::unique_ptr<const SherpaOnnxWave, decltype(release)> wav(read(path), release);
        if (!wav || wav->sample_rate != 16000 || wav->num_samples <= 0 || wav->num_samples > 16000*60)
            throw std::runtime_error("use a mono 16-bit PCM WAV, 16 kHz, up to 60 seconds");
        return {wav->samples, wav->samples + wav->num_samples};
    }

    void Test(int argc, char** argv)
    {
        const bool fromFile = std::string_view(argv[1]) == "--test-wav";
        if (argc != (fromFile ? 3 : 2)) throw std::runtime_error("usage: --test or --test-wav <file>");
        const auto profile = voice::Load(voice::Directory());
        const auto roster = VSC::ReadTestRoster();
        wchar_t local[32768]{};
        const auto length = GetEnvironmentVariableW(L"LOCALAPPDATA", local, static_cast<DWORD>(std::size(local)));
        if (!length || length >= std::size(local)) throw std::runtime_error("LOCALAPPDATA unavailable");
        const auto root = std::filesystem::path(local) / "SpeakUp";
        VSC::SherpaLoader api;
        if (auto error = api.Load(root.wstring()); !error.empty()) throw std::runtime_error(error);
        VSC::StreamingModelFiles model;
        model.SetPaths(root / "models" / "sherpa-onnx-streaming-zipformer-en-2023-06-26");
        for (const auto& path : {model.enc, model.dec, model.joi, model.tok})
            if (!std::filesystem::is_regular_file(path)) throw std::runtime_error("Missing model file: " + path);
        auto config = model.Config();
        const auto bpe = (std::filesystem::path(model.tok).parent_path() / "bpe.vocab").string();
        if (!roster.hotwords.empty()) {
            if (!std::filesystem::is_regular_file(bpe)) throw std::runtime_error("Missing hotword vocabulary: " + bpe);
            config.model_config.modeling_unit = "bpe";
            config.model_config.bpe_vocab = bpe.c_str();
            config.hotwords_buf = roster.hotwords.c_str();
            config.hotwords_buf_size = static_cast<int32_t>(roster.hotwords.size());
            config.hotwords_score = roster.hotwordScore;
        }
        const std::unique_ptr<const SherpaOnnxOnlineRecognizer, decltype(api.DestroyOnlineRecognizer)> recognizer(
            api.CreateOnlineRecognizer(&config), api.DestroyOnlineRecognizer);
        if (!recognizer) throw std::runtime_error("Sherpa could not initialize the installed voice model");
        std::cout << "Offline recognition test: " << roster.source << "\n"
                  << roster.candidates.size() << " candidate phrases, hotwords "
                  << (roster.hotwords.empty() ? "off" : "on") << ", match threshold " << roster.threshold
                  << ". Personal profile: "
                  << profile.aliases.size() << " corrections, " << profile.commands.size() << " trained commands.\n";
        for (;;) {
            if (!fromFile) {
                std::cout << "Press Enter to test one phrase, or type q to quit: " << std::flush;
                std::string line;
                if (!std::getline(std::cin, line) || line == "q") return;
            }
            const auto samples = fromFile ? ReadWave(argv[2]) : Capture();
            const std::unique_ptr<const SherpaOnnxOnlineStream, decltype(api.DestroyOnlineStream)> stream(
                api.CreateOnlineStream(recognizer.get()), api.DestroyOnlineStream);
            if (!stream) throw std::runtime_error("Sherpa could not create a recognition stream");
            api.AcceptWaveform(stream.get(), 16000, samples.data(), static_cast<int>(samples.size()));
            // Flush the streaming encoder's right context at the end of a fixed clip.
            const std::array<float, 8000> silence{};
            api.AcceptWaveform(stream.get(), 16000, silence.data(), static_cast<int>(silence.size()));
            api.OnlineStreamInputFinished(stream.get());
            while (api.IsOnlineStreamReady(recognizer.get(), stream.get()))
                api.DecodeOnlineStream(recognizer.get(), stream.get());
            const std::unique_ptr<const SherpaOnnxOnlineRecognizerResult, decltype(api.DestroyOnlineRecognizerResult)> result(
                api.GetOnlineStreamResult(recognizer.get(), stream.get()), api.DestroyOnlineRecognizerResult);
            if (!result) throw std::runtime_error("Sherpa returned no result object");
            const auto heard = VSC::NormalizePhrase(result->text ? result->text : "");
            std::cout << "\nHeard: " << (heard.empty() ? "(no speech recognized)" : heard) << '\n';
            if (roster.exact.contains(heard) ||
                std::find(roster.candidates.begin(), roster.candidates.end(), heard) != roster.candidates.end()) {
                std::cout << "Exact roster phrase: " << heard << '\n';
            } else if (const auto it = profile.aliases.find(heard); it != profile.aliases.end()) {
                std::cout << "Personal transcript correction: " << it->second
                          << (roster.exact.contains(it->second) ? "" : " (unavailable in this snapshot)") << '\n';
            } else {
                const auto acoustic = profile.commands.empty() ? std::string{} :
                    voice::Match(voice::Features(samples), profile.commands);
                if (!acoustic.empty()) std::cout << "Personal audio match: " << acoustic
                    << (roster.exact.contains(acoustic) ? "" : " (unavailable in this snapshot)") << '\n';
                else if (!roster.candidates.empty() && !heard.empty()) {
                    const auto best = VSC::BestFuzzyMatch(heard, roster.candidates);
                    std::cout << (best.score >= roster.threshold ? "Fuzzy match: " : "No match. Closest: ")
                              << best.phrase << " (text score "
                              << std::fixed << std::setprecision(2) << best.score << ")\n";
                } else std::cout << "No personal match.\n";
            }
            if (fromFile) return;
        }
    }
}

int main(int argc, char** argv)
{
    try {
        if (argc > 1 && (std::string_view(argv[1]) == "--test" || std::string_view(argv[1]) == "--test-wav")) {
            Test(argc, argv);
            return 0;
        }
        std::cout << "Speak Up personal voice trainer. Use your usual Skyrim microphone.\n";
        if (argc > 2) throw std::runtime_error("usage: SpeakUpTrainer.exe \"command phrase\"");
        auto phrase = VSC::NormalizePhrase(argc == 2 ? argv[1] :
            Prompt("Which existing command should this sound trigger? (example: cast close wounds)\n> "));
        if (phrase.empty() || phrase.size() > 96) throw std::runtime_error("enter a command between 1 and 96 bytes");
        const auto dir = voice::Directory();
        auto profile = voice::Load(dir);
        std::erase_if(profile.commands, [&](const auto& c) { return c.phrase == phrase; });
        if (profile.commands.size() >= voice::MaxCommands) throw std::runtime_error("personal command limit reached");

        voice::Examples examples;
        for (size_t i = 0; i < examples.size(); ++i)
            examples[i] = Record("Example " + std::to_string(i+1) + "/3: say the words you use for \"" + phrase + "\".");
        profile.commands.push_back(voice::Calibrate(phrase, std::move(examples)));
        if (voice::Match(Record("Check: say it once more, at your usual playing speed."), profile.commands) != phrase)
            throw std::runtime_error("held-out example did not match clearly; previous profile kept");
        if (voice::Match(Record("Contrast check: say a DIFFERENT, similar command you would not want to trigger this one."),
                         profile.commands) == phrase)
            throw std::runtime_error("contrast phrase also matched; choose more distinct words. Previous profile kept");
        voice::Save(dir, profile.commands.back());
        std::cout << "Saved \"" << phrase << "\" in " << dir << ". Restart Skyrim to load it.\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
