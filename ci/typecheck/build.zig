//! Cross-target Zig semantic/typecheck hub for Linux CI (ADR-0032 / M3).
//!
//! Performs `aarch64-macos` semantic analysis (`-fno-emit-bin`) across the
//! library root (`src/root.zig`), CLI entrypoint (`src/main.zig`), public C-ABI
//! SDK (`src/sdk/c_api.zig`), and all inline `test` blocks without invoking
//! `xcrun metal`, compiling `.m`/`.s` sources, or requiring a macOS SDK.

const std = @import("std");

/// Platform floor: macOS 26.0 on Apple Silicon (ADR-0011).
const macos_floor: std.SemanticVersion = .{ .major = 26, .minor = 0, .patch = 0 };

pub fn build(b: *std.Build) void {
    const target = b.resolveTargetQuery(.{
        .cpu_arch = .aarch64,
        .os_tag = .macos,
        .os_version_min = .{ .semver = macos_floor },
    });
    const optimize = b.standardOptimizeOption(.{});

    // Pure C ABI headers translated without macOS SDK paths (both use only
    // standard freestanding C headers <stddef.h> and <stdint.h>).
    const bridge_c = b.addTranslateC(.{
        .root_source_file = b.path("../../src/bridge/apple_bridge.h"),
        .target = target,
        .optimize = optimize,
    });
    const bridge_mod = bridge_c.createModule();

    const sdk_c = b.addTranslateC(.{
        .root_source_file = b.path("../../include/aminfer.h"),
        .target = target,
        .optimize = optimize,
    });

    const mod = b.addModule("aminfer", .{
        .root_source_file = b.path("../../src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    mod.addImport("apple_bridge", bridge_mod);
    mod.addAnonymousImport("aminfer_metallib", .{
        .root_source_file = b.path("stub.metallib"),
    });
    mod.addImport("aminfer", mod);

    const sdk_mod = b.createModule(.{
        .root_source_file = b.path("../../src/sdk/c_api.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "aminfer", .module = mod },
            .{ .name = "apple_bridge", .module = bridge_mod },
            .{ .name = "aminfer_sdk_c", .module = sdk_c.createModule() },
        },
    });

    const exe_mod = b.createModule(.{
        .root_source_file = b.path("../../src/main.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "aminfer", .module = mod },
        },
    });

    // Omit `b.installArtifact(...)` / `getEmittedBin()` so Zig builds each
    // Compile step with `-fno-emit-bin` (full Sema without macOS linking).
    const lib_check = b.addObject(.{
        .name = "aminfer-typecheck",
        .root_module = mod,
    });
    const exe_check = b.addExecutable(.{
        .name = "aminfer-cli-typecheck",
        .root_module = exe_mod,
    });
    const sdk_check = b.addObject(.{
        .name = "aminfer-sdk-typecheck",
        .root_module = sdk_mod,
    });

    const mod_test_check = b.addTest(.{ .root_module = mod });
    const exe_test_check = b.addTest(.{ .root_module = exe_mod });
    const sdk_test_check = b.addTest(.{ .root_module = sdk_mod });

    const check_step = b.step(
        "check",
        "Typecheck Zig core, CLI, C-ABI SDK, and test blocks with -fno-emit-bin",
    );
    check_step.dependOn(&lib_check.step);
    check_step.dependOn(&exe_check.step);
    check_step.dependOn(&sdk_check.step);
    check_step.dependOn(&mod_test_check.step);
    check_step.dependOn(&exe_test_check.step);
    check_step.dependOn(&sdk_test_check.step);

    b.getInstallStep().dependOn(check_step);
}
