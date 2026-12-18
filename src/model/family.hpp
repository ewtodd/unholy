// Which model a checkpoint holds, from its config.json, so the serving binary can pick the family's
// config, planner, step model and chat format.
#pragma once
#include "gufo/json.hpp"

namespace unholy::model {

enum class Family {
  Dsv4,      // DeepSeek-V4-Flash (and -Vision-Exp): model_type deepseek_v4
  Glm5Next,  // GLM-5.3-Flash: model_type glm5_next
  Hy4Flash,  // Hy4 flash: model_type hy_v4_flash
  NemoChonk, // NemoChonk Nano (Mistral 5 Nano): a Mistral params.json with hybrid_layer_pattern and gdp
};

// Throws for a model_type no family covers.
Family detect_family(const gufo::json::Value& config);
const char* family_name(Family f);

}  // namespace unholy::model
