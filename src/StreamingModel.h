#pragma once

#include "SherpaLoader.h"
#include <filesystem>

namespace VSC
{
    // sherpa borrows the strings in the config, so keep this object alive while decoding.
    struct StreamingModelFiles {
        std::string enc, dec, joi, tok;

        void SetPaths(const std::filesystem::path& dir)
        {
            enc = (dir / "encoder-epoch-99-avg-1-chunk-16-left-128.int8.onnx").string();
            dec = (dir / "decoder-epoch-99-avg-1-chunk-16-left-128.int8.onnx").string();
            joi = (dir / "joiner-epoch-99-avg-1-chunk-16-left-128.int8.onnx").string();
            tok = (dir / "tokens.txt").string();
        }

        SherpaOnnxOnlineRecognizerConfig Config() const
        {
            SherpaOnnxOnlineRecognizerConfig cfg{};
            cfg.feat_config.sample_rate = 16000;
            cfg.feat_config.feature_dim = 80;
            cfg.model_config.transducer.encoder = enc.c_str();
            cfg.model_config.transducer.decoder = dec.c_str();
            cfg.model_config.transducer.joiner = joi.c_str();
            cfg.model_config.tokens = tok.c_str();
            cfg.model_config.provider = "cpu";
            cfg.model_config.num_threads = 1;
            cfg.decoding_method = "modified_beam_search";
            cfg.max_active_paths = 4;
            return cfg;
        }
    };
}
