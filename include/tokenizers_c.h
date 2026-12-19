/*!
 *  Copyright (c) 2023 by Contributors
 * \file tokenizers_c.h
 * \brief C binding to tokenizers rust library
 *
 * OpenInfer fork (branch `openinfer`): the fallible entry points return an
 * int status (TOKENIZERS_OK = 0, TOKENIZERS_ERR = 1) instead of aborting on a
 * Rust panic; the message of the last failure on the calling thread is
 * available through tokenizers_last_error_message. The handle is guarded by a
 * mutex, so concurrent calls on one handle are sound; the string
 * out-parameters must still be read right after the matching call on the same
 * thread, and the (call, read) pair must be serialised when the handle is
 * shared across threads.
 */
#ifndef TOKENIZERS_C_H_
#define TOKENIZERS_C_H_

// The C API
#ifdef __cplusplus
extern "C" {
#endif

#include <stddef.h>
#include <stdint.h>

typedef void* TokenizerHandle;

enum {
    TOKENIZERS_OK = 0,
    TOKENIZERS_ERR = 1,
};

typedef struct {
    int* token_ids;
    size_t len;
} TokenizerEncodeResult;

/*! \brief Message of the last failed call on this thread, NULL after a
 * successful one. Valid until the next failing call on the same thread. */
const char* tokenizers_last_error_message(void);

/*! \brief Creates a tokenizer from a tokenizer.json blob, NULL on error. */
TokenizerHandle tokenizers_new_from_str(const char* json, size_t len);

/*! \brief Creates a byte-level BPE tokenizer from vocab/merges blobs, NULL on
 * error. */
TokenizerHandle byte_level_bpe_tokenizers_new_from_str(const char* vocab, size_t vocab_len,
                                                       const char* merges, size_t merges_len,
                                                       const char* added_tokens,
                                                       size_t added_tokens_len);

/*! \brief Encodes text (encode_fast: the call the Infire reference uses for
 * prompts). TOKENIZERS_ERR leaves *result untouched. */
int tokenizers_encode(TokenizerHandle handle, const char* data, size_t len, int add_special_token,
                      TokenizerEncodeResult* result);

int tokenizers_encode_batch(TokenizerHandle handle, const char** data, size_t* len,
                            size_t num_seqs, int add_special_token,
                            TokenizerEncodeResult* results);

void tokenizers_free_encode_results(TokenizerEncodeResult* results, size_t num_seqs);

/*! \brief Decodes ids; read the text with tokenizers_get_decode_str. */
int tokenizers_decode(TokenizerHandle handle, const uint32_t* data, size_t len,
                      int skip_special_token);

void tokenizers_get_decode_str(TokenizerHandle handle, const char** data, size_t* len);

/*! \brief Sets whether special added tokens are extracted during encoding.
 * The default (off) extracts them atomically, matching prompt encoding. */
int tokenizers_set_encode_special_tokens(TokenizerHandle handle, int value);

void tokenizers_get_vocab_size(TokenizerHandle handle, size_t* size);

void tokenizers_id_to_token(TokenizerHandle handle, uint32_t id, const char** data, size_t* len);

// tokenizers_token_to_id stores -1 to *id if the token is not in the vocab
void tokenizers_token_to_id(TokenizerHandle handle, const char* token, size_t len, int32_t* id);

void tokenizers_free(TokenizerHandle handle);

#ifdef __cplusplus
}
#endif
#endif  // TOKENIZERS_C_H_
