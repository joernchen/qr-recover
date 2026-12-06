CC ?= clang
CFLAGS ?= -O3 -Wall -Wextra

all: solve_osd

solve_osd: solve_osd.c
	$(CC) $(CFLAGS) $< -lm -o $@

clean:
	rm -f solve_osd
