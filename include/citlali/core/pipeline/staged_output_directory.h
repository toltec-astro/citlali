#pragma once

#include <cerrno>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <system_error>
#if defined(__APPLE__)
#include <sys/stdio.h>
#elif defined(__linux__)
#include <cstdio>
#include <random>
#include <fcntl.h>
#include <linux/magic.h>
#include <sys/stat.h>
#include <sys/vfs.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace citlali::pipeline {

// The server may already have exposed the prepared bytes. Callers may log
// this error, but must not rewrite the pending tree to report a failed run.
class UnconfirmedDirectoryPublication : public std::filesystem::filesystem_error {
public:
    using std::filesystem::filesystem_error::filesystem_error;
};

#ifdef __linux__
namespace detail {
// A retransmitted NFS LINK can report an error after the server committed it.
// Compare the links themselves: following them would also accept a separately
// created foreign symlink to the same directory.
inline void reconcile_publication_link(const std::filesystem::path &pending,
                                       const std::filesystem::path &output, int error) {
    struct stat source {}, final {};
    if (::lstat(pending.c_str(), &source) == 0 && S_ISLNK(source.st_mode) &&
        ::lstat(output.c_str(), &final) == 0) {
        if (source.st_dev == final.st_dev && source.st_ino == final.st_ino) return;
        if (error == EEXIST) {
            // A separate alias could expose our prepared data. Rewrite the
            // failure receipt only if the occupant is demonstrably unrelated.
            std::error_code inspected;
            if (!std::filesystem::equivalent(pending, output, inspected) && !inspected) {
                throw std::filesystem::filesystem_error("publish output without replacement",
                    pending, output, {error, std::generic_category()});
            }
        }
    }
    throw UnconfirmedDirectoryPublication(
        "could not confirm publication without replacement", pending, output,
        {error, std::generic_category()});
}
}  // namespace detail
#endif

// One direct native attempt owns one .pending directory. Failed attempts are
// deliberately retained for diagnosis. Publication never replaces any entry;
// this is visibility/ownership protection, not an fsync durability guarantee.
class StagedOutputDirectory {
public:
    explicit StagedOutputDirectory(const std::filesystem::path &output)
        : output_(output), staging_(output.string() + ".pending") {
        if (!output_.is_absolute() || output_.filename().empty()) {
            throw std::invalid_argument("output must name an absolute directory");
        }
        std::error_code error;
        const auto existing = std::filesystem::symlink_status(output_, error);
        if (error && error != std::errc::no_such_file_or_directory) {
            throw std::filesystem::filesystem_error("inspect output", output_, error);
        }
        if (existing.type() != std::filesystem::file_type::not_found) {
            throw std::runtime_error("output already exists: " + output_.string());
        }
        std::filesystem::create_directories(output_.parent_path());
#ifdef __linux__
        struct statfs mount {};
        if (::statfs(output_.parent_path().c_str(), &mount) == -1) {
            throw std::filesystem::filesystem_error(
                "identify output filesystem", output_, {errno, std::generic_category()});
        }
        if (mount.f_type == NFS_SUPER_MAGIC) {
            claim_nfs_staging();
            return;
        }
#endif
        // The return value, not a preceding exists() check, grants ownership.
        if (!std::filesystem::create_directory(staging_)) {
            throw std::runtime_error("pending output already claimed: " + staging_.string());
        }
    }

    StagedOutputDirectory(const StagedOutputDirectory &) = delete;
    StagedOutputDirectory &operator=(const StagedOutputDirectory &) = delete;
    StagedOutputDirectory(StagedOutputDirectory &&) = delete;
    StagedOutputDirectory &operator=(StagedOutputDirectory &&) = delete;

    const std::filesystem::path &staging() const noexcept { return staging_; }

    void publish() {
        if (published_) throw std::logic_error("output already published");
#ifdef __linux__
        if (!backing_.empty()) {
            // Link the symlink inode itself. LINK cannot overwrite a name,
            // and the relative target stays valid when the parent is moved.
            if (::linkat(AT_FDCWD, staging_.c_str(), AT_FDCWD, output_.c_str(), 0) != 0) {
                detail::reconcile_publication_link(staging_, output_, errno);
            }
            published_ = true;
            // The final name is the commit point. After that, reporting a
            // failed publication could make a caller write failure diagnostics
            // into an already published tree. Only unlink our temporary name.
            if (::unlink(staging_.c_str()) != 0) {
                const int error = errno;
                std::fprintf(stderr, "[warning] published %s; could not unlink %s (errno %d)\n",
                             output_.c_str(), staging_.c_str(), error);
            }
            return;
        }
#endif
#if defined(__APPLE__)
        const int result = ::renamex_np(staging_.c_str(), output_.c_str(), RENAME_EXCL);
#elif defined(__linux__) && defined(SYS_renameat2)
        // RENAME_NOREPLACE is Linux ABI flag 1; use the syscall so older glibc
        // declarations do not weaken the operation to an overwrite rename.
        const int result = static_cast<int>(::syscall(
            SYS_renameat2, AT_FDCWD, staging_.c_str(), AT_FDCWD, output_.c_str(), 1U));
#else
        throw std::runtime_error("atomic no-replace directory publication is unavailable");
#endif
#if defined(__APPLE__) || (defined(__linux__) && defined(SYS_renameat2))
        if (result != 0) {
            const auto error = std::error_code(errno, std::generic_category());
            throw std::filesystem::filesystem_error(
                "publish output without replacement", staging_, output_, error);
        }
        published_ = true;
#endif
    }

private:
#ifdef __linux__
    // NFS does not generally provide RENAME_NOREPLACE for directories. Keep
    // the bytes in one real sibling directory for the published name's lifetime.
    // The .pending alias keeps the ordinary failed-attempt inspection path.
    void claim_nfs_staging() {
        const auto parent = output_.parent_path();
        std::random_device random;
        while (backing_.empty()) {
            const auto path = parent / (".citlali-data-" + std::to_string(random()) +
                                        "-" + std::to_string(random()));
            if (path == output_) continue;
            std::error_code error;
            if (std::filesystem::create_directory(path, error)) {
                backing_ = path;
                continue;
            }
            if (error && error != std::errc::file_exists) {
                throw std::filesystem::filesystem_error("claim publication data", path, error);
            }
        }
        std::error_code error;
        std::filesystem::create_directory_symlink(backing_.filename(), staging_, error);
        if (error) {
            // The SYMLINK reply can likewise be lost. Its freshly allocated
            // random target identifies this claim. Preserve both names if an
            // I/O failure makes the outcome unknowable.
            std::error_code inspected;
            const auto target = std::filesystem::read_symlink(staging_, inspected);
            if (!inspected && target == backing_.filename()) return;
            if (error == std::errc::file_exists &&
                (!inspected || inspected == std::errc::invalid_argument)) {
                std::filesystem::remove(backing_);
                throw std::runtime_error("pending output already claimed: " + staging_.string());
            }
            throw std::filesystem::filesystem_error("could not confirm pending output claim",
                                                    backing_, staging_, error);
        }
    }

    std::filesystem::path backing_;
#endif
    std::filesystem::path output_, staging_;
    bool published_ = false;
};

}  // namespace citlali::pipeline
