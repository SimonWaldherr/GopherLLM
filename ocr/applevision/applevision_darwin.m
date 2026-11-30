//go:build darwin && !ios && cgo

#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#import <Vision/Vision.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "applevision.h"

struct gllm_ocr_input {
	CGPDFDocumentRef pdf;
	CGImageSourceRef image;
	size_t pages;
};

static const size_t max_image_extent = 4096;
static const size_t max_pdf_pages = 1000;

static void set_error(char **error, NSString *message) {
	*error = strdup(message.UTF8String ?: "native OCR failed");
}

bool gllm_ocr_available(void) {
	if (@available(macOS 10.15, *)) return true;
	return false;
}

gllm_ocr_input *gllm_ocr_open(const unsigned char *data, size_t length, bool pdf, char **error) {
	@autoreleasepool {
		gllm_ocr_input *input = calloc(1, sizeof(*input));
		if (input == NULL) {
			set_error(error, @"could not allocate OCR input");
			return NULL;
		}
		// Copy the bytes before retaining the Core Graphics objects between
		// cgo calls. The provider and image source can read data lazily.
		CFDataRef bytes = CFDataCreate(kCFAllocatorDefault, data, (CFIndex)length);
		if (bytes == NULL) {
			gllm_ocr_close(input);
			set_error(error, @"could not copy OCR input");
			return NULL;
		}
		NSString *reason = nil;
		if (pdf) {
			CGDataProviderRef provider = CGDataProviderCreateWithCFData(bytes);
			if (provider != NULL) {
				input->pdf = CGPDFDocumentCreateWithProvider(provider);
				CGDataProviderRelease(provider);
			}
			if (input->pdf == NULL) {
				reason = @"could not open PDF";
			} else if (!CGPDFDocumentIsUnlocked(input->pdf)) {
				reason = @"PDF requires a password";
			} else {
				input->pages = CGPDFDocumentGetNumberOfPages(input->pdf);
				if (input->pages == 0 || input->pages > max_pdf_pages) {
					reason = @"PDF must contain between 1 and 1000 pages";
				}
			}
		} else {
			input->image = CGImageSourceCreateWithData(bytes, NULL);
			if (input->image == NULL || CGImageSourceGetCount(input->image) == 0) {
				reason = @"could not open image";
			}
			input->pages = 1;
		}
		CFRelease(bytes);
		if (reason != nil) {
			gllm_ocr_close(input);
			set_error(error, reason);
			return NULL;
		}
		return input;
	}
}

void gllm_ocr_close(gllm_ocr_input *input) {
	if (input->pdf != NULL) CGPDFDocumentRelease(input->pdf);
	if (input->image != NULL) CFRelease(input->image);
	free(input);
}

size_t gllm_ocr_page_count(const gllm_ocr_input *input) {
	return input->pages;
}

static CGImageRef copy_pdf_image(CGPDFDocumentRef document, size_t index) {
	CGPDFPageRef page = CGPDFDocumentGetPage(document, index + 1);
	if (page == NULL) return NULL;
	CGRect crop = CGPDFPageGetBoxRect(page, kCGPDFCropBox);
	CGFloat width = CGRectGetWidth(crop);
	CGFloat height = CGRectGetHeight(crop);
	if (!isfinite(width) || !isfinite(height) || width <= 0 || height <= 0) return NULL;
	if (CGPDFPageGetRotationAngle(page) % 180 != 0) {
		CGFloat temporary = width;
		width = height;
		height = temporary;
	}
	CGFloat scale = fmin(3, max_image_extent / fmax(width, height));
	width = fmin(ceil(width * scale), max_image_extent);
	height = fmin(ceil(height * scale), max_image_extent);
	if (width < 1 || height < 1) return NULL;
	CGColorSpaceRef colors = CGColorSpaceCreateDeviceRGB();
	if (colors == NULL) return NULL;
	CGContextRef context = CGBitmapContextCreate(NULL, (size_t)width, (size_t)height, 8, 0,
		colors, (CGBitmapInfo)kCGImageAlphaNoneSkipLast);
	CGColorSpaceRelease(colors);
	if (context == NULL) return NULL;
	CGRect bounds = CGRectMake(0, 0, width, height);
	CGContextSetRGBFillColor(context, 1, 1, 1, 1);
	CGContextFillRect(context, bounds);
	CGContextConcatCTM(context, CGPDFPageGetDrawingTransform(page, kCGPDFCropBox, bounds, 0, true));
	CGContextDrawPDFPage(context, page);
	CGImageRef image = CGBitmapContextCreateImage(context);
	CGContextRelease(context);
	return image;
}

static CGImageRef copy_source_image(CGImageSourceRef source) {
	// Transform using the embedded orientation and downsample larger images
	// before passing them to Vision.
	NSDictionary *options = @{
		(NSString *)kCGImageSourceCreateThumbnailFromImageAlways: @YES,
		(NSString *)kCGImageSourceCreateThumbnailWithTransform: @YES,
		(NSString *)kCGImageSourceThumbnailMaxPixelSize: @(max_image_extent),
	};
	return CGImageSourceCreateThumbnailAtIndex(source, 0, (CFDictionaryRef)options);
}

static char *recognize_image(CGImageRef image, const char *languages, char **error)
	API_AVAILABLE(macos(10.15)) {
	VNRecognizeTextRequest *request = [[[VNRecognizeTextRequest alloc] init] autorelease];
	request.recognitionLevel = VNRequestTextRecognitionLevelAccurate;
	// Use a single device for all stages, including on macOS versions before
	// the per-stage device APIs. The accelerator path can fail in headless
	// CLI processes although the same request succeeds on the CPU.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
	request.usesCPUOnly = YES;
#pragma clang diagnostic pop
	NSError *failure = nil;
	if (languages[0] != '\0') {
		NSArray<NSString *> *list = [[NSString stringWithUTF8String:languages] componentsSeparatedByString:@","];
		if (list == nil) {
			set_error(error, @"recognition languages must be valid UTF-8");
			return NULL;
		}
		if (@available(macOS 12.0, *)) {
			NSArray<NSString *> *supported = [request supportedRecognitionLanguagesAndReturnError:&failure];
			if (supported == nil) {
				set_error(error, failure.localizedDescription ?: @"could not query Vision recognition languages");
				return NULL;
			}
			for (NSString *language in list) {
				if (![supported containsObject:language]) {
					set_error(error, [NSString stringWithFormat:@"unsupported Vision language %@", language]);
					return NULL;
				}
			}
		}
		request.recognitionLanguages = list;
	} else if (@available(macOS 13.0, *)) {
		request.automaticallyDetectsLanguage = YES;
	}
	VNImageRequestHandler *handler = [[[VNImageRequestHandler alloc] initWithCGImage:image options:@{}] autorelease];
	if (![handler performRequests:@[request] error:&failure]) {
		set_error(error, failure.localizedDescription ?: @"Vision could not perform text recognition");
		return NULL;
	}
	NSMutableArray *lines = [NSMutableArray arrayWithCapacity:request.results.count];
	for (VNRecognizedTextObservation *observation in request.results) {
		VNRecognizedText *candidate = [observation topCandidates:1].firstObject;
		if (candidate.string.length == 0) continue;
		CGRect bounds = observation.boundingBox;
		[lines addObject:@{
			@"text": candidate.string,
			@"confidence": @(candidate.confidence),
			@"box": @{
				@"x": @(CGRectGetMinX(bounds)),
				@"y": @(1 - CGRectGetMaxY(bounds)),
				@"width": @(CGRectGetWidth(bounds)),
				@"height": @(CGRectGetHeight(bounds)),
			},
		}];
	}
	NSData *json = [NSJSONSerialization dataWithJSONObject:lines options:0 error:&failure];
	if (json == nil) {
		set_error(error, failure.localizedDescription);
		return NULL;
	}
	return strndup(json.bytes, json.length);
}

char *gllm_ocr_recognize_page(const gllm_ocr_input *input, size_t index, const char *languages, char **error) {
	@autoreleasepool {
		if (@available(macOS 10.15, *)) {
			CGImageRef image = input->pdf != NULL ? copy_pdf_image(input->pdf, index) : copy_source_image(input->image);
			if (image == NULL) {
				set_error(error, @"could not decode page");
				return NULL;
			}
			char *result = recognize_image(image, languages, error);
			CGImageRelease(image);
			return result;
		}
		set_error(error, @"macOS Vision is unavailable");
		return NULL;
	}
}
