package llm

import "strings"

// IsImageError reports whether a provider error is about IMAGE/multimodal input
// (models that don't accept image blocks, malformed data URIs, image too large,
// unknown content type…). The harness maps it to its dedicated image_error
// terminal reason so the user gets "switch to a vision model" instead of a
// generic model_error.
//
// Deliberately conservative: the message must mention an image/vision concept
// AND a failure keyword. An error that merely embeds an image URL/path (e.g. a
// 500 from an upstream page) will not match unless it also says something like
// "unsupported"/"invalid".
func IsImageError(err error) bool {
	if err == nil {
		return false
	}
	m := strings.ToLower(err.Error())
	if !strings.Contains(m, "image") && !strings.Contains(m, "vision") && !strings.Contains(m, "multimodal") {
		return false
	}
	for _, k := range []string{
		"does not support", "doesn't support", "not supported", "unsupported",
		"invalid", "unexpected", "unsupported_media", "cannot", "can't", "unable",
		"content type", "content_type", "input_image", "image_url",
		"too large", "too big", "exceeds", "decode", "format",
	} {
		if strings.Contains(m, k) {
			return true
		}
	}
	return false
}
