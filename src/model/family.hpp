// Which model a checkpoint holds, from its config.json, so the serving binary can pick the family's
// config, planner, step model and chat format.
#pragma once
#include "gufo/json.hpp"

namespace unholy::model {

enum class Family {
  Hy4Flash,  // Hy4 flash: model_type hy_v4_flash
  NemoChonk, // NemoChonk Nano (Mistral 5 Nano): a Mistral params.json with hybrid_layer_pattern and gdp
};

// Throws for a model_type no family covers (DeepSeek-V4-Flash and GLM-5.3-Flash: tools/retired.sh).
Family detect_family(const gufo::json::Value& config);

}  // namespace unholy::model
