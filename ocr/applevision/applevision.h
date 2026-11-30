#ifndef GOPHERLLM_APPLEVISION_H
#define GOPHERLLM_APPLEVISION_H

#include <stdbool.h>
#include <stddef.h>

typedef struct gllm_ocr_input gllm_ocr_input;

bool gllm_ocr_available(void);
gllm_ocr_input *gllm_ocr_open(const unsigned char *data, size_t length, bool pdf, char **error);
void gllm_ocr_close(gllm_ocr_input *input);
size_t gllm_ocr_page_count(const gllm_ocr_input *input);
char *gllm_ocr_recognize_page(const gllm_ocr_input *input, size_t index, const char *languages, char **error);

#endif
