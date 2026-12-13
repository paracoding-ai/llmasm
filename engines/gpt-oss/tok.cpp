// oss_tok: tokenizer service for engine_oss. Loads only the vocabulary of the GGUF (no weights) through libllama, so prompts are
// tokenised exactly as the reference does.  Protocol (stdin/stdout):
//   E <add_special> <parse_special> <nbytes>\n<bytes>  ->  "<n> id id ...\n"
//   V\n  -> one hex-encoded piece per token id        C\n -> "<nbytes>\n<bytes>" (the model's chat template)
#include "llama.h"
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
static void nolog(enum ggml_log_level, const char *, void *) {}
int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: oss_tok model.gguf\n"); return 1; }
    llama_log_set(nolog, nullptr); llama_backend_init();
    llama_model_params mp = llama_model_default_params(); mp.vocab_only = true;
    llama_model * m = llama_model_load_from_file(argv[1], mp); if (!m) { fprintf(stderr, "vocab load failed\n"); return 1; }
    const llama_vocab * v = llama_model_get_vocab(m); int n = llama_vocab_n_tokens(v);
    printf("READY %d\n", n); fflush(stdout); char line[256];
    while (fgets(line, sizeof line, stdin)) {
        if (line[0] == 'E') { int as = 0, ps = 1; long nb = 0; sscanf(line + 1, "%d %d %ld", &as, &ps, &nb); std::string s(nb, 0); if (nb && fread(&s[0], 1, nb, stdin) != (size_t) nb) return 1;
            std::vector<llama_token> t(nb + 16); int k = llama_tokenize(v, s.data(), nb, t.data(), t.size(), as, ps);
            if (k < 0) { t.resize(-k); k = llama_tokenize(v, s.data(), nb, t.data(), t.size(), as, ps); }
            printf("%d", k); for (int i = 0; i < k; i++) printf(" %d", t[i]); printf("\n");
        } else if (line[0] == 'V') { char buf[1024];
            for (int i = 0; i < n; i++) { int k = llama_token_to_piece(v, i, buf, sizeof buf, 0, true); if (k < 0) k = 0; for (int j = 0; j < k; j++) printf("%02x", (unsigned char) buf[j]); printf("\n"); }
        } else if (line[0] == 'C') { const char * c = llama_model_chat_template(m, nullptr); long nb = c ? strlen(c) : 0; printf("%ld\n", nb); if (nb) fwrite(c, 1, nb, stdout); }
        fflush(stdout);
    }
    return 0;
}
