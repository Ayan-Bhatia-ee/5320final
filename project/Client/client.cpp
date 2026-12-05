#include <stdio.h>
#include <stdlib.h>
#include <assert.h>
#include <unistd.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <string.h>
#include <sys/types.h>
#include <sys/socket.h>
#include <arpa/inet.h>
#include <netinet/in.h>
#include <time.h>
#include <chrono>

#define PORT 8091
#define BLOCKSIZE 8192
#define MAX_BLOCKSIZE 16384
#define HEADER 2
#define DONE_BIT (1 << 7)

void handle_input(int argc, char* argv[], int* sleep_time, char** ip,
		char** filename, int* blocksize) {
	int x;
	extern char *optarg;
	extern int optind, optopt, opterr;

	while ((x = getopt(argc, argv, ":s:f:i:b:")) != -1) {
		switch (x) {
		case 's':
			*sleep_time = atoi(optarg);
			printf("sleep is set to %d optarg\n", *sleep_time);
			break;
		case 'i':
			*ip = optarg;
			printf("ip is set to %s\n", *ip);
			break;
		case 'f':
			*filename = optarg;
			printf("filename is %s\n", *filename);
			break;
		case 'b':
			*blocksize = atoi(optarg);
			printf("blocksize is %d\n", *blocksize);
			break;
		case ':':
			printf("-%c without parameter\n", optopt);
			break;
		}
	}
}

int main(int argc, char* argv[]) {

	char* file = strdup("vmlinuz.tar");
	char* ip_addr = strdup("10.10.7.1");
	int sleep_time = 5;
	int blocksize = BLOCKSIZE;
	handle_input(argc, argv, &sleep_time, &ip_addr, &file, &blocksize);

	//
	FILE* fp = fopen(file, "r");
	if (fp == NULL) {
		perror("invalid file");
		exit(EXIT_FAILURE);
	}

	//
	fseek(fp, 0, SEEK_END); // seek to end of file
	int file_size = ftell(fp); // get current file pointer
	fseek(fp, 0, SEEK_SET); // seek back to beginning of file

	//
	unsigned char* buff = (unsigned char*) (malloc(
			sizeof(unsigned char) * file_size));
	if (buff == NULL) {
		perror("not enough space");
		fclose(fp);
		exit(EXIT_FAILURE);
	}

	//
	int bytes_read = fread(&buff[0], sizeof(unsigned char), file_size, fp);
	printf("bytes_read %d\n", bytes_read);

	//
	int remainder = bytes_read % blocksize;
	int loops = bytes_read / blocksize;

	//printf("loops %d remainder %d\n",loops,remainder);

	//
	int sockfd;
	struct sockaddr_in servaddr;
	int opt = 1;

	// Creating socket file descriptor
	if ((sockfd = socket(AF_INET, SOCK_DGRAM, 0)) < 0) {
		perror("socket creation failed");
		exit(EXIT_FAILURE);
	}

	memset(&servaddr, 0, sizeof(servaddr));

#ifdef __APPLE__
	// macOS requires setting these socket options separately.
	if (setsockopt(sockfd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt))) {
		perror("setsockopt SO_REUSEADDR");
		exit(EXIT_FAILURE);
	}

	if (setsockopt(sockfd, SOL_SOCKET, SO_REUSEPORT, &opt, sizeof(opt))) {
		perror("setsockopt SO_REUSEPORT");
		exit(EXIT_FAILURE);
	}
#else
	if (setsockopt(sockfd, SOL_SOCKET, SO_REUSEADDR | SO_REUSEPORT, &opt,
			sizeof(opt))) {
		perror("sockopt");
		exit(EXIT_FAILURE);
	}
#endif

	bzero(&servaddr, sizeof(servaddr));
	// Filling server information
	servaddr.sin_family = AF_INET;
	servaddr.sin_port = htons(PORT);
	//inet_aton(ip_addr, &servaddr.sin_addr.s_addr);
	servaddr.sin_addr.s_addr = inet_addr(ip_addr);

	if (inet_pton(AF_INET, ip_addr, (&(servaddr.sin_addr))) < 0)
		perror("inet");

	//
	int n;

	sleep(1);

	//
	unsigned char local[MAX_BLOCKSIZE + HEADER];
	std::chrono::steady_clock::time_point send_start;
	size_t packets_attempted = 0;
	size_t send_errors = 0;
	size_t payload_bytes_sent = 0;
	auto send_packet = [&](int payload_size) {
		if (packets_attempted++ == 0) send_start = std::chrono::steady_clock::now();
		const ssize_t sent = sendto(sockfd, local, payload_size + HEADER, 0,
				(const struct sockaddr *) &servaddr, sizeof(servaddr));
		if (sent == payload_size + HEADER) {
			payload_bytes_sent += payload_size;
		} else if (++send_errors == 1) {
			if (sent < 0) perror("sendto");
			else fprintf(stderr, "sendto returned a short datagram write\n");
		}
	};

	// send chunk size bytes
	for (n = 0; n < loops - 1; n++) {
		//
		memcpy(&local[HEADER], &buff[n * blocksize], blocksize);

		//
		char high = blocksize >> 8;
		char low = blocksize & 0xFF;

		//
		local[0] = low;
		local[1] = high;

		// sleep for a bit you will likely need to sleep if you are running client and server on one board
		if (sleep_time)
			usleep(sleep_time);

		//
		send_packet(blocksize);
	}

	// if no remainder send the last chunk with done bit
	if (remainder == 0) {

		//
		memcpy(&local[HEADER], &buff[n * blocksize], blocksize);

		//
		char high = blocksize >> 8;
		char low = blocksize & 0xFF;

		//
		local[0] = low;
		local[1] = high | DONE_BIT;

		send_packet(blocksize);
		n++;
	}
	// if remainder then send last chunk as normal
	else {

		//
		memcpy(&local[HEADER], &buff[n * blocksize], blocksize);

		//
		char high = blocksize >> 8;
		char low = blocksize & 0xFF;

		//
		local[0] = low;
		local[1] = high;

		//
		send_packet(blocksize);

		n++;
	}

	// send remaining pieces
	if (remainder) {

		//
		memcpy(&local[HEADER], &buff[loops * blocksize], remainder);

		//
		char high = remainder >> 8;
		char low = remainder & 0xFF;

		//
		local[0] = low;
		local[1] = high | DONE_BIT;

		send_packet(remainder);
		n++;
	}

	const double send_seconds = std::chrono::duration<double>(
			std::chrono::steady_clock::now() - send_start).count();
	printf("Client send (-s %d us, -b %d): %zu payload bytes accepted by socket, "
	       "%zu datagrams, %zu send errors | %.6f s | %.3f Mb/s\n",
	       sleep_time, blocksize, payload_bytes_sent, packets_attempted - send_errors,
	       send_errors, send_seconds, send_seconds > 0 ? payload_bytes_sent * 8.0e-6 / send_seconds : 0.0);
	fflush(stdout);
	sleep(10);
	close(sockfd);
	fclose(fp);
	free(buff);
	return 0;

}
