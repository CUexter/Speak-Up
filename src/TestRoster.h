#pragma once

#include "PersonalVoice.h"
#include <fstream>
#include <unordered_set>
#include <nlohmann/json.hpp>
#include <windows.h>

namespace VSC
{
    // Only the most recently loaded character; no form pointers or save data.
    struct TestRoster {
        std::string source;
        std::unordered_set<std::string> exact;
        std::vector<std::string> candidates;
        std::string hotwords;
        float hotwordScore = 1.5f;
        float threshold = 0.62f;
    };
    NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(TestRoster, source, exact, candidates, hotwords, hotwordScore, threshold)

    inline void WriteTestRoster(const TestRoster& roster)
    {
        const auto dir = PersonalVoice::Directory();
        std::filesystem::create_directories(dir);
        const auto temp = dir / ("roster-" + std::to_string(GetCurrentProcessId()) + ".tmp");
        std::ofstream out;
        out.exceptions(std::ios::badbit | std::ios::failbit);
        out.open(temp);
        out << nlohmann::json(roster);
        out.close();
        if (!MoveFileExW(temp.c_str(), (dir / "roster.json").c_str(), MOVEFILE_REPLACE_EXISTING))
            throw std::runtime_error("could not publish roster snapshot");
    }

    inline TestRoster ReadTestRoster()
    {
        const auto dir = PersonalVoice::Directory();
        std::ifstream in(dir / "roster.json");
        if (!in && !std::filesystem::exists(dir / "roster.json"))
            in.open(dir / "partial-roster.json");
        if (!in) throw std::runtime_error("No roster snapshot yet. Load your save once with the Personal Voice override enabled.");
        return nlohmann::json::parse(in).get<TestRoster>();
    }
}
