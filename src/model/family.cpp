#include "model/family.hpp"

#include "model/nemochonk.hpp"

#include <stdexcept>
#include <string>

namespace unholy::model {

Family detect_family(const gufo::json::Value& config) {
  if (is_nemochonk_params(config)) return Family::NemoChonk;
  const std::string type = config.member_str("model_type");
  if (type == "deepseek_v4") return Family::Dsv4;
  if (type == "glm5_next") return Family::Glm5Next;
  if (type == "hy_v4_flash") return Family::Hy4Flash;
  throw std::runtime_error("unsupported checkpoint: model_type '" + type + "' (supported: deepseek_v4, glm5_next, hy_v4_flash, Mistral params.json of NemoChonk)");
}

const char* family_name(Family f) {
  switch (f) {
    case Family::Dsv4: return "DeepSeek-V4";
    case Family::Glm5Next: return "GLM-5.3-Flash";
    case Family::Hy4Flash: return "Hy4 flash";
    case Family::NemoChonk: return "NemoChonk Nano";
  }
  return "?";
}

}  // namespace unholy::model
