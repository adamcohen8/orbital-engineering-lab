#pragma once
// macOS POSIX example. Own both pipes and the child. No shell or global SIGPIPE changes.
#include "docking.hpp"
#include <cerrno>
#include <chrono>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>
#include <crt_externs.h>

namespace oel {
class WorkerPipe {
    int fd=-1;
    pid_t pid=-1;
public:
    std::string receive(size_t limitBytes) {
        std::string line;
        const auto limit=std::chrono::steady_clock::now()+std::chrono::seconds(15);
        while (line.size()<=limitBytes) {
            auto ms=std::chrono::duration_cast<std::chrono::milliseconds>(
                limit-std::chrono::steady_clock::now()).count();
            pollfd p{fd,POLLIN,0};
            char ch=0;
            require(ms>0 && poll(&p,1,int(ms))==1 && recv(fd,&ch,1,0)==1);
            if (ch=='\n') return line;
            line.push_back(ch);
        }
        throw std::runtime_error("worker frame too long");
    }
    WorkerPipe(const WorkerPipe&)=delete;
    WorkerPipe& operator=(const WorkerPipe&)=delete;
    explicit WorkerPipe(const std::string& executable) {
        int ends[2];
        require(!executable.empty() && executable.front()=='/' && socketpair(AF_UNIX,SOCK_STREAM,0,ends)==0);
        fd=ends[0];
        posix_spawn_file_actions_t actions;
        int ok=posix_spawn_file_actions_init(&actions);
        bool initialized=ok==0;
        if (!ok) ok=posix_spawn_file_actions_adddup2(&actions,ends[1],STDIN_FILENO);
        if (!ok) ok=posix_spawn_file_actions_adddup2(&actions,ends[1],STDOUT_FILENO);
        if (!ok) ok=posix_spawn_file_actions_addclose(&actions,ends[0]);
        if (!ok) ok=posix_spawn_file_actions_addclose(&actions,ends[1]);
        char* argv[]={const_cast<char*>(executable.c_str()),nullptr};
        pid_t child=-1;
        if (!ok) ok=posix_spawn(&child,argv[0],&actions,nullptr,argv,*_NSGetEnviron());
        if (initialized) posix_spawn_file_actions_destroy(&actions);
        ::close(ends[1]);
        if (!ok) pid=child;
        try {
            int one=1;
            require(!ok && !setsockopt(fd,SOL_SOCKET,SO_NOSIGPIPE,&one,sizeof(one)));
        } catch (...) { close(); throw; }
    }
    void writeLine(const std::string& packet) {
        require(send(fd,packet.data(),packet.size(),0)==ssize_t(packet.size()));
    }
    void close() noexcept {
        if (fd>=0) { ::close(fd); fd=-1; }
        if (pid<=0) return;
        for (int i=0;i<200;i++) {
            auto result=waitpid(pid,nullptr,WNOHANG);
            if (result==pid || (result<0 && errno==ECHILD)) { pid=-1; return; }
            usleep(10000);
        }
        kill(pid,SIGKILL);
        while (waitpid(pid,nullptr,0)<0 && errno==EINTR) {}
        pid=-1;
    }
    ~WorkerPipe() { close(); }
};

class Worker {
    WorkerPipe pipe;
    unsigned tick=0;
    Frame latest;
    Frame receive() { return Decoder(pipe.receive(2048)).read(); }
public:
    explicit Worker(const std::string& executable) : pipe(executable), latest(receive()) {
        require(latest.tick=="0");
    }
    void close() noexcept { pipe.close(); }
    const Frame& frame() const { return latest; }
    const Frame& step(const std::string& action) {
        auto packet=request(tick+1,action);
        try {
            pipe.writeLine(packet);
            auto f=receive();
            require(f.tick==std::to_string(tick+1) && (action=="coast")==f.receipt.empty());
            latest=std::move(f);
            ++tick;
            return latest;
        } catch (...) { close(); throw; }
    }
};
} // namespace oel
