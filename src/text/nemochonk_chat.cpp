#include "text/nemochonk_chat.hpp"

#include <algorithm>
#include <memory>
#include <string>
#include <vector>

namespace unholy::text {

namespace {

constexpr std::string_view kThink = "[THINK]", kEndThink = "[/THINK]", kToolCalls = "[TOOL_CALLS]",
                           kArgs = "[ARGS]";

// A message's text: a string, or its parts in order (null / absent: empty): text concatenated, each image an [IMG]
// placeholder with its URL appended to `images` (null: images refused). As mistral-common's _maybe_put_image_first, a
// list of text parts followed by one image puts the image first (empty text parts dropped first, as there).
std::string text_of(const json::Value* content, const char* role, std::vector<std::string>* images = nullptr) {
  if (!content || content->is_null()) return {};
  if (content->is_string()) return content->str();
  if (!content->is_array()) throw ChatError(std::string(role) + " message content must be a string or a list");
  struct Part {
    bool image = false;
    std::string text;  // the text, or the image's URL
  };
  std::vector<Part> parts;
  for (const json::Value& part : content->items()) {
    if (part.is_string()) {
      if (!part.str().empty()) parts.push_back({false, part.str()});
      continue;
    }
    const std::string type = part.get_str("type");
    if (type == "text") {
      if (std::string t = part.get_str("text"); !t.empty()) parts.push_back({false, std::move(t)});
    } else if (type == "image_url" || type == "image") {
      if (!images) throw ChatError(std::string("images are not supported in ") + role + " messages");
      const json::Value* u = part.find("image_url");
      if (u && u->is_object()) u = u->find("url");
      if (!u) u = part.find("image");
      if (!u || !u->is_string()) throw ChatError("image part without a URL");
      parts.push_back({true, u->str()});
    } else {
      throw ChatError("unsupported content part type '" + type + "'");
    }
  }
  if (parts.size() >= 2 && parts.back().image &&
      std::all_of(parts.begin(), parts.end() - 1, [](const Part& x) { return !x.image; }))
    std::rotate(parts.begin(), parts.end() - 1, parts.end());
  std::string out;
  for (Part& x : parts) {
    if (!x.image) {
      out += x.text;
      continue;
    }
    out += "[IMG]";
    images->push_back(std::move(x.text));
  }
  return out;
}

std::string effort_of(const json::Value& req) {
  const json::Value* e = req.find("reasoning_effort");
  if (!e || e->is_null())
    if (const json::Value* k = req.find("chat_template_kwargs"); k && k->is_object()) e = k->find("reasoning_effort");
  if (!e || e->is_null()) return "high";
  if (!e->is_string()) throw ChatError("reasoning_effort must be a string");
  const std::string v = e->str();
  if (v == "low" || v == "high" || v == "max") return v;
  if (v == "none" || v == "minimal") return "low";
  if (v == "medium") return "high";
  if (v == "xhigh") return "max";
  throw ChatError("reasoning_effort '" + v + "' is not supported (low, high, max)");
}

// json.dumps of [tool.model_dump(exclude strict)].
std::string tools_json(const json::Value& tools) {
  json::Value arr = json::Value::array();
  for (const json::Value& t : tools.items()) {
    if (t.get_str("type", "function") != "function") throw ChatError("only function tools are supported");
    const json::Value* f = t.find("function");
    if (!f || !f->is_object()) throw ChatError("tool without a function");
    json::Value fn = json::Value::object();
    fn.set("name", json::Value(f->get_str("name")));
    const json::Value* d = f->find("description");
    fn.set("description", json::Value(d && d->is_string() ? d->str() : std::string()));
    const json::Value* p = f->find("parameters");
    fn.set("parameters", p && !p->is_null() ? *p : json::Value::object());
    json::Value tool = json::Value::object();
    tool.set("type", json::Value("function"));
    tool.set("function", std::move(fn));
    arr.push_back(std::move(tool));
  }
  return arr.dump_py();
}

// Tool-call arguments as mistral-common re-serializes them (json.loads when it parses, else the string).
std::string args_json(const json::Value* args) {
  if (!args || args->is_null()) return json::Value::object().dump_py();
  if (!args->is_string()) return args->dump_py();
  try {
    return json::parse(args->str()).dump_py();
  } catch (const std::exception&) {
    return json::Value(args->str()).dump_py();
  }
}

size_t held_back(std::string_view buf, std::string_view marker) {
  // The longest suffix of buf that is a proper prefix of marker: it may still become the marker.
  for (size_t n = std::min(buf.size(), marker.size() - 1); n > 0; --n)
    if (buf.substr(buf.size() - n) == marker.substr(0, n)) return n;
  return 0;
}

}  // namespace

RenderedChat nemochonk_render_request(const json::Value& req) {
  const json::Value* messages = req.find("messages");
  if (!messages || !messages->is_array() || messages->size() == 0) throw ChatError("messages must be a non-empty list");
  const json::Value* tools = req.find("tools");
  const bool have_tools = tools && tools->is_array() && tools->size() > 0;
  const std::string effort = effort_of(req);
  const std::string last = messages->items().back().get_str("role");
  if (last != "user" && last != "tool")
    throw ChatError("the last message must be from the user or a tool (got '" + last + "')");

  RenderedChat r;
  std::string& p = r.prompt;
  p = "<s>";
  bool first_user = true;
  for (const json::Value& m : messages->items()) {
    const std::string role = m.get_str("role");
    if (role == "system" || role == "developer") {
      p += "[SYSTEM_PROMPT]" + text_of(m.find("content"), "system") + "[/SYSTEM_PROMPT]";
    } else if (role == "user") {
      if (first_user) {
        if (have_tools) p += "[AVAILABLE_TOOLS]" + tools_json(*tools) + "[/AVAILABLE_TOOLS]";
        json::Value settings = json::Value::object();
        settings.set("reasoning_effort", json::Value(effort));
        p += "[MODEL_SETTINGS]" + settings.dump_py() + "[/MODEL_SETTINGS]";
        first_user = false;
      }
      p += "[INST]" + text_of(m.find("content"), "user", &r.images) + "[/INST]";
    } else if (role == "assistant") {
      std::string reasoning;
      for (const char* key : {"reasoning_content", "reasoning"})
        if (const json::Value* v = m.find(key); v && v->is_string() && !v->str().empty()) reasoning = v->str();
      const std::string content = text_of(m.find("content"), "assistant");
      const json::Value* calls = m.find("tool_calls");
      const bool have_calls = calls && calls->is_array() && calls->size() > 0;
      if (content.empty() && !have_calls && reasoning.empty())
        throw ChatError("assistant message must have content or tool_calls");
      if (!reasoning.empty()) p += std::string(kThink) + reasoning + std::string(kEndThink);
      p += content;
      if (have_calls)
        for (const json::Value& c : calls->items()) {
          const json::Value* f = c.find("function");
          if (!f || !f->is_object()) throw ChatError("tool call without a function");
          p += std::string(kToolCalls) + f->get_str("name") + std::string(kArgs) + args_json(f->find("arguments"));
        }
      p += "</s>";
    } else if (role == "tool") {
      p += "[TOOL_RESULTS]" + text_of(m.find("content"), "tool", &r.images) + "[/TOOL_RESULTS]";
    } else {
      throw ChatError("unsupported role '" + role + "'");
    }
  }
  return r;
}

void NemoChonkOutputParser::emit_call(ParsedDelta& out) {
  std::string args = buf_;
  const size_t b = args.find_first_not_of(" \t\r\n"), e = args.find_last_not_of(" \t\r\n");
  args = b == std::string::npos ? std::string() : args.substr(b, e - b + 1);
  try {
    const json::Value v = json::parse(args);
    out.tool_calls.push_back(ToolCall{name_, args});
    (void)v;
    ++n_calls_;
  } catch (const std::exception& ex) {
    out.log.push_back("tool call '" + name_ + "' with arguments that are not JSON (" + ex.what() + "): returned as text");
    out.content += std::string(kToolCalls) + name_ + std::string(kArgs) + buf_;
  }
  buf_.clear();
  name_.clear();
}

void NemoChonkOutputParser::step(ParsedDelta& out, bool final) {
  for (;;) {
    switch (state_) {
      case State::Start:
        if (buf_.compare(0, kThink.size(), kThink) == 0) {
          buf_.erase(0, kThink.size());
          state_ = State::Reasoning;
          continue;
        }
        if (!final && buf_.size() < kThink.size() && kThink.compare(0, buf_.size(), buf_) == 0) return;
        state_ = State::Content;
        continue;
      case State::Reasoning: {
        const size_t at = buf_.find(kEndThink);
        if (at != std::string::npos) {
          out.reasoning += buf_.substr(0, at);
          buf_.erase(0, at + kEndThink.size());
          state_ = State::Content;
          continue;
        }
        const size_t keep = final ? 0 : held_back(buf_, kEndThink);
        out.reasoning += buf_.substr(0, buf_.size() - keep);
        buf_.erase(0, buf_.size() - keep);
        return;
      }
      case State::Content: {
        const size_t at = buf_.find(kToolCalls);
        if (at != std::string::npos) {
          out.content += buf_.substr(0, at);
          buf_.erase(0, at + kToolCalls.size());
          state_ = State::Name;
          continue;
        }
        const size_t keep = final ? 0 : held_back(buf_, kToolCalls);
        out.content += buf_.substr(0, buf_.size() - keep);
        buf_.erase(0, buf_.size() - keep);
        return;
      }
      case State::Name: {
        const size_t at = buf_.find(kArgs);
        if (at != std::string::npos) {
          name_ = buf_.substr(0, at);
          buf_.erase(0, at + kArgs.size());
          state_ = State::Args;
          continue;
        }
        if (final) {
          out.log.push_back("tool call without [ARGS] at the end of the completion: returned as text");
          out.content += std::string(kToolCalls) + buf_;
          buf_.clear();
        }
        return;
      }
      case State::Args: {
        const size_t at = buf_.find(kToolCalls);
        if (at != std::string::npos) {
          const std::string rest = buf_.substr(at + kToolCalls.size());
          buf_.resize(at);
          emit_call(out);
          buf_ = rest;
          state_ = State::Name;
          continue;
        }
        if (final) emit_call(out);
        return;
      }
    }
  }
}

void NemoChonkOutputParser::feed(std::string_view text, ParsedDelta& out) {
  buf_.append(text);
  step(out, false);
}

void NemoChonkOutputParser::finish(ParsedDelta& out) { step(out, true); }

const ChatFormat& nemochonk_chat_format() {
  struct Format final : ChatFormat {
    RenderedChat render(const json::Value& request) const override { return nemochonk_render_request(request); }
    std::unique_ptr<ChatParser> parser(bool, const json::Value*) const override {
      return std::make_unique<NemoChonkOutputParser>();
    }
  };
  static const Format f;
  return f;
}

}  // namespace unholy::text
