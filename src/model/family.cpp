#include "model/family.hpp"

#include "model/nemochonk.hpp"

#include <stdexcept>
#include <string>

namespace unholy::model {

Family detect_family(const gufo::json::Value& config) {
  if (is_nemochonk_params(config)) return Family::NemoChonk;
  const std::string type = config.member_str("model_type");
  if (type == "hy_v4_flash") return Family::Hy4Flash;
  if (type == "deepseek_v4" || type == "glm5_next")
    throw std::runtime_error("model_type '" + type + "' was retired from this build: tools/retired.sh builds the tag "
                             "deepseek-glm-final, which serves it");
  throw std::runtime_error("unsupported checkpoint: model_type '" + type +
                           "' (supported: hy_v4_flash, Mistral params.json of NemoChonk)");
}

}  // namespace unholy::model
