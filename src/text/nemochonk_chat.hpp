// NemoChonk Nano (Mistral 5 Nano) chat format: mistral-common's InstructTokenizerV15 (tekken v15) rendering and the
// completion's reasoning / tool-call markup.
//
// nemochonk_render_request() renders an OpenAI chat request the way vLLM's Mistral path does (transformers'
// MistralCommonBackend -> ChatCompletionRequest.from_openai -> encode_chat_completion), as prompt text whose special
// tokens are their strings (Tokenizer::load_tekken cuts them out again):
//   <s>, then each message in order:
//   system / developer  [SYSTEM_PROMPT]text[/SYSTEM_PROMPT]
//   user (the first)    [AVAILABLE_TOOLS]json.dumps(tools)[/AVAILABLE_TOOLS] (with tools)
//                       [MODEL_SETTINGS]{"reasoning_effort": "<effort>"}[/MODEL_SETTINGS] [INST]text[/INST]
//   user (later)        [INST]text[/INST]
//   assistant           [THINK]reasoning[/THINK] (from reasoning / reasoning_content) text, then per tool call
//                       [TOOL_CALLS]name[ARGS]json.dumps(arguments), then </s>
//   tool                [TOOL_RESULTS]text[/TOOL_RESULTS]
// Tools as Tool.model_dump without "strict": {"type", "function": {"name", "description" ("" when absent),
// "parameters" ({} when absent)}}; tool-call arguments given as JSON text are parsed and re-dumped (json.dumps,
// ensure_ascii=False), text that is not JSON is dumped as a string. reasoning_effort (or chat_template_kwargs'):
// low / high / max as given; none / minimal -> low, medium -> high, xhigh -> max; absent -> high. Images (image_url
// parts of user and tool messages) become one [IMG] placeholder each, their URLs in RenderedChat::images in order
// (vision::nemochonk_expand_images makes each the image's block); a list of text parts ending in one image puts the
// image first (mistral-common's force_img_first). Images elsewhere are refused (ChatError), and so is a conversation
// that does not end with a user or tool message (mistral-common serves no continuation of an assistant message).
//
// Departures: text parts of one message are concatenated before tokenization (mistral-common encodes each part on
// its own; the token boundary can differ where two parts meet), and special-token strings typed in message text
// become those tokens (mistral-common keeps them as text; an [IMG] typed in text then counts as an image).
//
// NemoChonkOutputParser: a completion starting with [THINK] is reasoning up to [/THINK], content after it; in the
// content, [TOOL_CALLS]name[ARGS]{arguments} calls (several follow each other) start at the first [TOOL_CALLS] and
// run to the end. A call's arguments must parse as JSON; one that does not, or a call without [ARGS] at the end of
// the stream, goes back as content text (ParsedDelta::log says why).
#pragma once
#include <string>
#include <string_view>

#include "text/chat_format.hpp"

namespace unholy::text {

RenderedChat nemochonk_render_request(const json::Value& request);

class NemoChonkOutputParser final : public ChatParser {
 public:
  NemoChonkOutputParser() = default;
  void feed(std::string_view text, ParsedDelta& out) override;
  void finish(ParsedDelta& out) override;
  bool saw_tool_calls() const override { return n_calls_ > 0; }

 private:
  enum class State { Start, Reasoning, Content, Name, Args };
  void step(ParsedDelta& out, bool final);
  void emit_call(ParsedDelta& out);

  State state_ = State::Start;
  std::string buf_;   // not yet processed
  std::string name_;  // the open call's name
  int n_calls_ = 0;
};

const ChatFormat& nemochonk_chat_format();

}  // namespace unholy::text
