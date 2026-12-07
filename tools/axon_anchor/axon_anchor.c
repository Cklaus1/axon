/* Zero-Python Native Symbol Anchor Indexer (`axon-anchor`), compiled via `axon-polyglot build --bin -O 3`.
 *
 * Scans Python, Rust, TypeScript, and C/C++ source files for symbol definitions and prints
 * `L<line>: <trimmed_line[:96]>` matching `axon_rsi_dispatch.extract_symbol_anchors` at native speed (<2ms).
 * Usage: axon-anchor <file_path> [max_symbols]
 */
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int is_ident_start(unsigned char c) {
    return isalpha(c) || c == '_';
}

static int has_prefix(const char *s, const char *pfx) {
    size_t n = strlen(pfx);
    return strncmp(s, pfx, n) == 0;
}

static const char *skip_ws(const char *s) {
    while (*s == ' ' || *s == '\t') s++;
    return s;
}

static int match_symbol_line(const char *raw) {
    const char *p = skip_ws(raw);
    if (has_prefix(p, "export ")) {
        p = skip_ws(p + 7);
    }
    if (has_prefix(p, "pub")) {
        const char *q = p + 3;
        if (*q == '(') {
            const char *close = strchr(q, ')');
            if (!close) return 0;
            q = close + 1;
        }
        if (*q == ' ' || *q == '\t') {
            p = skip_ws(q);
        }
    }
    if (has_prefix(p, "async ") || has_prefix(p, "async\t")) {
        p = skip_ws(p + 5);
    }
    static const char *const kws[] = {
        "fn", "struct", "enum", "trait", "impl", "def", "class", "function", NULL
    };
    for (int i = 0; kws[i] != NULL; i++) {
        size_t kl = strlen(kws[i]);
        if (strncmp(p, kws[i], kl) == 0 && (p[kl] == ' ' || p[kl] == '\t')) {
            const char *name = skip_ws(p + kl);
            if (is_ident_start((unsigned char)*name)) {
                return 1;
            }
        }
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: axon-anchor <file_path> [max_symbols]\n");
        return 2;
    }
    long max_syms = 35;
    if (argc >= 3) {
        max_syms = strtol(argv[2], NULL, 10);
        if (max_syms <= 0) max_syms = 35;
    }
    FILE *fp = fopen(argv[1], "rb");
    if (!fp) {
        return 1;
    }
    char buf[4096];
    long line_no = 0;
    long count = 0;
    while (fgets(buf, (int)sizeof(buf), fp) != NULL) {
        size_t len = strlen(buf);
        int ended_line = (len > 0 && buf[len - 1] == '\n');
        line_no++;
        while (len > 0 && (buf[len - 1] == '\n' || buf[len - 1] == '\r')) {
            buf[--len] = '\0';
        }
        if (match_symbol_line(buf)) {
            const char *t = skip_ws(buf);
            size_t tl = strlen(t);
            while (tl > 0 && (t[tl - 1] == ' ' || t[tl - 1] == '\t')) tl--;
            if (tl > 96) tl = 96;
            printf("L%ld: %.*s\n", line_no, (int)tl, t);
            if (++count >= max_syms) break;
        }
        if (!ended_line) {
            int ch;
            while ((ch = fgetc(fp)) != EOF && ch != '\n') {}
        }
    }
    fclose(fp);
    return 0;
}
