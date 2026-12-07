#!/bin/bash
# client.sh - send a file to the Ultra96 encoder at the packet rate the design can sustain.
#
# 1. On the board, start the encoder first (it waits for packets):   ./encoder out.bin
# 2. On the host computer, run:                                       ./client.sh [file] [board_ip]
# 3. When the client finishes, decode on the board and compare:       ./decoder out.bin decoded && cmp decoded <file>
#
# SLEEP_US is the client's -s option (microseconds between packets). It must be the SMALLEST value at which the
# encoder received the whole file and the decoded output matched the original (measured with the sweep described
# in the project handout). BLOCK is the client's -b option; the encoder's default block size is 8192, so any value
# up to 8192 works with ./encoder as-is.

FILE=${1:-vmlinuz.tar}
IP=${2:-10.10.7.1}
SLEEP_US=${SLEEP_US:-0}
BLOCK=${BLOCK:-1024}
CLIENT=${CLIENT:-./client}

if ! [[ "$SLEEP_US" =~ ^[0-9]+$ ]]; then
	echo "client.sh: set SLEEP_US (the client's -s value) to your smallest passing delay, e.g. SLEEP_US=150 ./client.sh" >&2
	exit 1
fi
if [ ! -f "$FILE" ]; then
	echo "client.sh: input file '$FILE' not found" >&2
	exit 1
fi
if [ ! -x "$CLIENT" ]; then
	echo "client.sh: client binary '$CLIENT' not found (build it with 'make client')" >&2
	exit 1
fi

now() { date +%s.%N 2>/dev/null | grep -v N || date +%s; }   # fractional seconds where supported

SIZE=$(wc -c < "$FILE" | tr -d ' ')
echo "sending $FILE ($SIZE bytes) to $IP with -s $SLEEP_US -b $BLOCK"

START=$(now)
"$CLIENT" -s "$SLEEP_US" -f "$FILE" -i "$IP" -b "$BLOCK"
STATUS=$?
END=$(now)

# The provided client sleeps 1 s before sending and 10 s after the last packet; subtract those 11 s.
awk -v size="$SIZE" -v a="$START" -v b="$END" 'BEGIN {
	t = b - a - 11
	if (t > 0) printf("elapsed %.2f s (%.2f s sending): %.1f Mb/s\n", b - a, t, size * 8 / 1e6 / t)
	else       printf("elapsed %.2f s\n", b - a)
}'
exit $STATUS
