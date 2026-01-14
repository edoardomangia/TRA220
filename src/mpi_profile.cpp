/*
 * MPI PMPI-based byte profiler.
 */

#include <mpi.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

namespace {
FILE *g_fp = nullptr;
int g_rank = -1;
double g_t0 = 0.0;

std::string hostname() {
  char buf[256];
  if (gethostname(buf, sizeof(buf)) != 0) {
    return "unknown";
  }
  buf[sizeof(buf) - 1] = '\0';
  return std::string(buf);
}

int type_size(MPI_Datatype dtype) {
  if (dtype == MPI_DATATYPE_NULL) {
    return 0;
  }
  int size = 0;
  if (PMPI_Type_size(dtype, &size) != MPI_SUCCESS) {
    return 0;
  }
  return size;
}

std::string expand_template(const std::string &templ, int rank) {
  std::string out;
  out.reserve(templ.size() + 32);
  const std::string host = hostname();
  const std::string pid = std::to_string(getpid());
  const std::string rstr = std::to_string(rank);

  for (std::size_t i = 0; i < templ.size(); ++i) {
    if (templ[i] != '%' || i + 1 >= templ.size()) {
      out.push_back(templ[i]);
      continue;
    }
    char code = templ[i + 1];
    if (code == 'h') {
      out += host;
      ++i;
    } else if (code == 'p') {
      out += pid;
      ++i;
    } else if (code == 'r') {
      out += rstr;
      ++i;
    } else {
      out.push_back(templ[i]);
    }
  }
  return out;
}

void ensure_dir(const std::string &path) {
  if (path.empty()) {
    return;
  }
  std::size_t pos = path.find_last_of('/');
  if (pos == std::string::npos) {
    return;
  }
  std::string dir = path.substr(0, pos);
  if (dir.empty()) {
    return;
  }
  if (mkdir(dir.c_str(), 0777) != 0 && errno != EEXIST) {
    return;
  }
}

void open_log() {
  const char *templ_env = std::getenv("MPI_PROFILE_FILE");
  const char *dir_env = std::getenv("MPI_PROFILE_DIR");
  std::string templ;
  if (templ_env && templ_env[0]) {
    templ = templ_env;
  } else {
    std::string dir = dir_env && dir_env[0] ? dir_env : "output";
    templ = dir + "/mpi_profile_%h_rank%r_pid%p.csv";
  }

  std::string path = expand_template(templ, g_rank);
  ensure_dir(path);
  g_fp = std::fopen(path.c_str(), "w");
  if (!g_fp) {
    return;
  }
  std::fprintf(g_fp,
               "time_s,rank,op,dir,peer,tag,count,datatype_size,bytes,"
               "comm_size\n");
  std::fflush(g_fp);
}

void log_event(const char *op, const char *dir, int peer, int tag, int count,
               MPI_Datatype dtype, std::size_t bytes, MPI_Comm comm) {
  if (!g_fp) {
    return;
  }
  int size = type_size(dtype);
  int comm_size = 0;
  if (comm != MPI_COMM_NULL) {
    PMPI_Comm_size(comm, &comm_size);
  }
  double t = PMPI_Wtime() - g_t0;
  std::fprintf(g_fp, "%.6f,%d,%s,%s,%d,%d,%d,%d,%zu,%d\n", t, g_rank, op,
               dir, peer, tag, count, size, bytes, comm_size);
}

std::size_t bytes_for(int count, MPI_Datatype dtype) {
  if (count <= 0) {
    return 0;
  }
  int size = type_size(dtype);
  if (size <= 0) {
    return 0;
  }
  return static_cast<std::size_t>(count) * static_cast<std::size_t>(size);
}
} // namespace

extern "C" {

int MPI_Init(int *argc, char ***argv) {
  int ret = PMPI_Init(argc, argv);
  PMPI_Comm_rank(MPI_COMM_WORLD, &g_rank);
  g_t0 = PMPI_Wtime();
  open_log();
  return ret;
}

int MPI_Init_thread(int *argc, char ***argv, int required, int *provided) {
  int ret = PMPI_Init_thread(argc, argv, required, provided);
  PMPI_Comm_rank(MPI_COMM_WORLD, &g_rank);
  g_t0 = PMPI_Wtime();
  open_log();
  return ret;
}

int MPI_Finalize() {
  if (g_fp) {
    std::fflush(g_fp);
    std::fclose(g_fp);
    g_fp = nullptr;
  }
  return PMPI_Finalize();
}

int MPI_Send(const void *buf, int count, MPI_Datatype datatype, int dest,
             int tag, MPI_Comm comm) {
  std::size_t bytes = bytes_for(count, datatype);
  log_event("MPI_Send", "send", dest, tag, count, datatype, bytes, comm);
  return PMPI_Send(buf, count, datatype, dest, tag, comm);
}

int MPI_Recv(void *buf, int count, MPI_Datatype datatype, int source, int tag,
             MPI_Comm comm, MPI_Status *status) {
  MPI_Status tmp;
  MPI_Status *stat = status == MPI_STATUS_IGNORE ? &tmp : status;
  int ret = PMPI_Recv(buf, count, datatype, source, tag, comm, stat);
  int actual = 0;
  PMPI_Get_count(stat, datatype, &actual);
  std::size_t bytes = bytes_for(actual, datatype);
  log_event("MPI_Recv", "recv", source, tag, actual, datatype, bytes, comm);
  return ret;
}

int MPI_Sendrecv(const void *sendbuf, int sendcount, MPI_Datatype sendtype,
                 int dest, int sendtag, void *recvbuf, int recvcount,
                 MPI_Datatype recvtype, int source, int recvtag, MPI_Comm comm,
                 MPI_Status *status) {
  MPI_Status tmp;
  MPI_Status *stat = status == MPI_STATUS_IGNORE ? &tmp : status;
  std::size_t send_bytes = bytes_for(sendcount, sendtype);
  log_event("MPI_Sendrecv", "send", dest, sendtag, sendcount, sendtype,
            send_bytes, comm);
  int ret = PMPI_Sendrecv(sendbuf, sendcount, sendtype, dest, sendtag, recvbuf,
                          recvcount, recvtype, source, recvtag, comm, stat);
  int actual = 0;
  PMPI_Get_count(stat, recvtype, &actual);
  std::size_t recv_bytes = bytes_for(actual, recvtype);
  log_event("MPI_Sendrecv", "recv", source, recvtag, actual, recvtype,
            recv_bytes, comm);
  return ret;
}

int MPI_Isend(const void *buf, int count, MPI_Datatype datatype, int dest,
              int tag, MPI_Comm comm, MPI_Request *request) {
  std::size_t bytes = bytes_for(count, datatype);
  log_event("MPI_Isend", "send", dest, tag, count, datatype, bytes, comm);
  return PMPI_Isend(buf, count, datatype, dest, tag, comm, request);
}

int MPI_Irecv(void *buf, int count, MPI_Datatype datatype, int source, int tag,
              MPI_Comm comm, MPI_Request *request) {
  std::size_t bytes = bytes_for(count, datatype);
  log_event("MPI_Irecv", "recv", source, tag, count, datatype, bytes, comm);
  return PMPI_Irecv(buf, count, datatype, source, tag, comm, request);
}

int MPI_Bcast(void *buffer, int count, MPI_Datatype datatype, int root,
              MPI_Comm comm) {
  int rank = 0;
  PMPI_Comm_rank(comm, &rank);
  std::size_t bytes = bytes_for(count, datatype);
  const char *dir = rank == root ? "collective_send" : "collective_recv";
  log_event("MPI_Bcast", dir, root, 0, count, datatype, bytes, comm);
  return PMPI_Bcast(buffer, count, datatype, root, comm);
}

int MPI_Reduce(const void *sendbuf, void *recvbuf, int count,
               MPI_Datatype datatype, MPI_Op op, int root, MPI_Comm comm) {
  int rank = 0;
  PMPI_Comm_rank(comm, &rank);
  std::size_t bytes = bytes_for(count, datatype);
  const char *dir = rank == root ? "collective_recv" : "collective_send";
  log_event("MPI_Reduce", dir, root, 0, count, datatype, bytes, comm);
  return PMPI_Reduce(sendbuf, recvbuf, count, datatype, op, root, comm);
}

int MPI_Allreduce(const void *sendbuf, void *recvbuf, int count,
                  MPI_Datatype datatype, MPI_Op op, MPI_Comm comm) {
  std::size_t bytes = bytes_for(count, datatype);
  log_event("MPI_Allreduce", "collective_send", -1, 0, count, datatype, bytes,
            comm);
  log_event("MPI_Allreduce", "collective_recv", -1, 0, count, datatype, bytes,
            comm);
  return PMPI_Allreduce(sendbuf, recvbuf, count, datatype, op, comm);
}

int MPI_Gather(const void *sendbuf, int sendcount, MPI_Datatype sendtype,
               void *recvbuf, int recvcount, MPI_Datatype recvtype, int root,
               MPI_Comm comm) {
  int rank = 0;
  PMPI_Comm_rank(comm, &rank);
  std::size_t send_bytes = bytes_for(sendcount, sendtype);
  log_event("MPI_Gather", "collective_send", root, 0, sendcount, sendtype,
            send_bytes, comm);
  if (rank == root) {
    int comm_size = 0;
    PMPI_Comm_size(comm, &comm_size);
    std::size_t recv_bytes =
        bytes_for(recvcount * comm_size, recvtype);
    log_event("MPI_Gather", "collective_recv", root, 0, recvcount * comm_size,
              recvtype, recv_bytes, comm);
  }
  return PMPI_Gather(sendbuf, sendcount, sendtype, recvbuf, recvcount, recvtype,
                     root, comm);
}

int MPI_Scatter(const void *sendbuf, int sendcount, MPI_Datatype sendtype,
                void *recvbuf, int recvcount, MPI_Datatype recvtype, int root,
                MPI_Comm comm) {
  int rank = 0;
  PMPI_Comm_rank(comm, &rank);
  if (rank == root) {
    int comm_size = 0;
    PMPI_Comm_size(comm, &comm_size);
    std::size_t send_bytes =
        bytes_for(sendcount * comm_size, sendtype);
    log_event("MPI_Scatter", "collective_send", root, 0,
              sendcount * comm_size, sendtype, send_bytes, comm);
  }
  std::size_t recv_bytes = bytes_for(recvcount, recvtype);
  log_event("MPI_Scatter", "collective_recv", root, 0, recvcount, recvtype,
            recv_bytes, comm);
  return PMPI_Scatter(sendbuf, sendcount, sendtype, recvbuf, recvcount,
                      recvtype, root, comm);
}

int MPI_Allgather(const void *sendbuf, int sendcount, MPI_Datatype sendtype,
                  void *recvbuf, int recvcount, MPI_Datatype recvtype,
                  MPI_Comm comm) {
  int comm_size = 0;
  PMPI_Comm_size(comm, &comm_size);
  std::size_t send_bytes = bytes_for(sendcount, sendtype);
  std::size_t recv_bytes =
      bytes_for(recvcount * comm_size, recvtype);
  log_event("MPI_Allgather", "collective_send", -1, 0, sendcount, sendtype,
            send_bytes, comm);
  log_event("MPI_Allgather", "collective_recv", -1, 0,
            recvcount * comm_size, recvtype, recv_bytes, comm);
  return PMPI_Allgather(sendbuf, sendcount, sendtype, recvbuf, recvcount,
                        recvtype, comm);
}

int MPI_Alltoall(const void *sendbuf, int sendcount, MPI_Datatype sendtype,
                 void *recvbuf, int recvcount, MPI_Datatype recvtype,
                 MPI_Comm comm) {
  int comm_size = 0;
  PMPI_Comm_size(comm, &comm_size);
  std::size_t send_bytes =
      bytes_for(sendcount * comm_size, sendtype);
  std::size_t recv_bytes =
      bytes_for(recvcount * comm_size, recvtype);
  log_event("MPI_Alltoall", "collective_send", -1, 0,
            sendcount * comm_size, sendtype, send_bytes, comm);
  log_event("MPI_Alltoall", "collective_recv", -1, 0,
            recvcount * comm_size, recvtype, recv_bytes, comm);
  return PMPI_Alltoall(sendbuf, sendcount, sendtype, recvbuf, recvcount,
                       recvtype, comm);
}

} // extern "C"
