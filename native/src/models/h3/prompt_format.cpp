#include "models/h3/prompt_format.h"

#include "core/parse.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <format>
#include <string>
#include <utility>
#include <vector>

namespace tela::model::prompt_format {
namespace {

std::string unescape_parens(std::string_view text) {
  std::string out;
  out.reserve(text.size());
  for (std::size_t i = 0; i < text.size(); ++i) {
    if (text[i] == '\\' && i + 1 < text.size() && (text[i + 1] == '(' || text[i + 1] == ')')) {
      out.push_back(text[++i]);
    } else {
      out.push_back(text[i]);
    }
  }
  return out;
}

bool is_weight(std::string_view text) {
  text = parse::trim(text);
  if (text.empty()) return false;
  std::size_t i = (text.front() == '+' || text.front() == '-') ? 1 : 0;
  bool has_digit = false, has_dot = false;
  for (; i < text.size(); ++i) {
    const char c = text[i];
    if (c >= '0' && c <= '9') has_digit = true;
    else if (c == '.' && !has_dot) has_dot = true;
    else return false;
  }
  return has_digit;
}

bool is_escaped(std::string_view text, std::size_t at) {
  return at > 0 && text[at - 1] == '\\';
}

std::size_t matching_paren(std::string_view text, std::size_t open) {
  int depth = 1;
  for (std::size_t i = open + 1; i < text.size(); ++i) {
    if (text[i] == '\\' && i + 1 < text.size() && (text[i + 1] == '(' || text[i + 1] == ')')) {
      ++i;
      continue;
    }
    if (text[i] == '(') ++depth;
    else if (text[i] == ')') {
      if (--depth == 0) return i;
    }
  }
  return std::string_view::npos;
}

}

std::string strip_weights(std::string_view text) {
  std::string out;
  out.reserve(text.size());
  for (std::size_t i = 0; i < text.size();) {
    if (text[i] == '\\' && i + 1 < text.size() && (text[i + 1] == '(' || text[i + 1] == ')')) {
      out.push_back(text[i]);
      out.push_back(text[i + 1]);
      i += 2;
      continue;
    }
    if (text[i] == '(' && !is_escaped(text, i)) {
      const std::size_t close = matching_paren(text, i);
      if (close != std::string_view::npos) {
        const std::string_view inner = text.substr(i + 1, close - i - 1);
        const std::size_t colon = inner.rfind(':');
        const bool weight_position = colon != std::string_view::npos && colon > 0 &&
                                     !std::isdigit(static_cast<unsigned char>(inner[colon - 1]));
        if (weight_position && is_weight(inner.substr(colon + 1))) {
          out.append(inner.substr(0, colon));
          i = close + 1;
          continue;
        }
      }
    }
    out.push_back(text[i++]);
  }
  return out;
}

std::span<const std::pair<std::string_view, std::int32_t>> added_tokens() {
  static constexpr std::array<std::pair<std::string_view, std::int32_t>, 7> k_tokens = {{
      {"<d>", 151669},
      {"</d>", 151670},
      {"<|cutoff|>", 151671},
      {"<|lyrics_start|>", 151672},
      {"<|lyrics_end|>", 151673},
      {"<|caption_start|>", 151674},
      {"<|caption_end|>", 151675},
  }};
  return k_tokens;
}

text_encoder::Tokens format_sheets(const text_encoder::Tokenizer& tok, std::span<const text_encoder::Picture> sheets,
                                   const text_encoder::Config& cfg, std::string_view picture_label) {
  text_encoder::Tokens out;
  std::vector<std::pair<int, int>> spans;
  for (std::size_t i = 0; i < sheets.size(); ++i) {
    std::string label(picture_label);
    const int idx = sheets[i].label_index > 0 ? sheets[i].label_index : int(i + 1);
    if (const std::size_t at = label.find("%d"); at != std::string::npos)
      label.replace(at, 2, std::to_string(idx));
    text_encoder::append_text(out, tok, label);
    text_encoder::append_vision(out, tok, sheets[i].h, sheets[i].w, cfg.patch_size, cfg.spatial_merge, spans);
  }
  text_encoder::fill_positions(out, spans, 0, 0.f, cfg.spatial_merge);
  return out;
}

text_encoder::Tokens format_sheets(const text_encoder::Tokenizer& tok, const text_encoder::Picture& sheet,
                                   const text_encoder::Config& cfg, std::string_view picture_label) {
  return format_sheets(tok, std::span(&sheet, 1), cfg, picture_label);
}

text_encoder::Tokens format_clip(const text_encoder::Tokenizer& tok, const text_encoder::Clip& clip,
                                 const text_encoder::Config& cfg, int prefix_rows, float prefix_position) {
  text_encoder::Tokens out;
  std::vector<std::pair<int, int>> spans;
  for (const std::string& segment : clip.prefix_segments) text_encoder::append_text(out, tok, segment);
  int audio_idx = 0;
  for (std::size_t v = 0; v < clip.videos.size(); ++v) {
    const text_encoder::Video& video = clip.videos[v];
    if (video.has_soundtrack) {
      const int a_idx = video.audio_label_index > 0 ? video.audio_label_index : ++audio_idx;
      audio_idx = std::max(audio_idx, a_idx);
      text_encoder::append_text(out, tok, std::format(k_audio_tag, a_idx));
    }
    if (!video.frames.empty()) {
      const int v_idx = video.label_index > 0 ? video.label_index : int(v + 1);
      text_encoder::append_text(out, tok, std::format(k_video_tag, v_idx));
      const int n = int(video.frames.size());
      const int padded = (n % 2 == 1) ? n + 1 : n;
      for (int i = 0; i < padded; i += 2) {
        const double t0 = double(std::min(i, n - 1)) / 2.0;
        const double t1 = double(std::min(i + 1, n - 1)) / 2.0;
        text_encoder::append_text(out, tok, std::format(k_seconds_tag, (t0 + t1) / 2.0));
        const text_encoder::Picture& frame = video.frames[std::size_t(std::min(i, n - 1))];
        text_encoder::append_vision(out, tok, frame.h, frame.w, cfg.patch_size, cfg.spatial_merge, spans);
      }
    }
  }
  for (int a = 0; a < clip.standalone_audio_count; ++a)
    text_encoder::append_text(out, tok, std::format(k_audio_tag, ++audio_idx));

  text_encoder::append_text(out, tok, unescape_parens(strip_weights(clip.prompt)));
  text_encoder::fill_positions(out, spans, prefix_rows, prefix_position, cfg.spatial_merge);
  return out;
}

text_encoder::Batch encode(text_encoder::Encoder& encoder, std::span<const text_encoder::Picture> sheets,
                           std::span<const text_encoder::Clip> clips, std::optional<text_encoder::Prefix> cached,
                           cudaStream_t stream, bool save_prefix, std::string_view picture_label) {
  const text_encoder::Tokenizer& tok = text_encoder::tokenizer(encoder);
  const text_encoder::Config& cfg = text_encoder::config(encoder);
  const text_encoder::Tokens head =
      sheets.empty() ? text_encoder::Tokens{} : format_sheets(tok, sheets, cfg, picture_label);
  std::vector<text_encoder::Tokens> clip_tokens;
  clip_tokens.reserve(clips.size());
  for (const text_encoder::Clip& clip : clips) {
    clip_tokens.push_back(format_clip(tok, clip, cfg, int(head.ids.size()), head.next));
  }
  return text_encoder::encode(encoder, head, sheets, clip_tokens, clips, std::move(cached), stream, save_prefix);
}

text_encoder::Batch encode(text_encoder::Encoder& encoder, const text_encoder::Picture& sheet,
                           std::span<const text_encoder::Clip> clips, std::optional<text_encoder::Prefix> cached,
                           cudaStream_t stream, bool save_prefix, std::string_view picture_label) {
  return encode(encoder, std::span(&sheet, 1), clips, std::move(cached), stream, save_prefix, picture_label);
}

}
