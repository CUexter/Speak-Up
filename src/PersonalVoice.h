#pragma once

#include <array>
#include <filesystem>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace VSC::PersonalVoice
{
    // 16 kHz mono. One spectral frame every 20 ms.
    using Frame = std::array<float, 16>;
    using Example = std::vector<Frame>;
    using Examples = std::array<Example, 3>;
    constexpr size_t MaxSamples = 16000 * 4;
    constexpr size_t MaxCommands = 16;

    Example Features(std::span<const float> samples);
    struct Command {
        std::string phrase;
        Examples examples;
        float limit;
    };
    Command Calibrate(std::string phrase, Examples examples);
    std::string Match(const Example& sample, const std::vector<Command>& commands);

    struct Profile {
        std::unordered_map<std::string, std::string> aliases;
        std::vector<Command> commands;
    };
    std::filesystem::path Directory();
    Profile Load(const std::filesystem::path& dir);
    void Save(const std::filesystem::path& dir, const Command& command);
}
