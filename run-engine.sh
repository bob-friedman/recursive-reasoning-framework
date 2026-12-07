#!/usr/bin/env bash
# Execute from the root of the 'rrf' directory

# ==============================================================================
# STANDARD EXECUTION
# ==============================================================================
# Run a standard, attended session. This will block the terminal until complete.
# python3 -m core.harness --env state_machine --tasks task_1_blue task_2_green


# ==============================================================================
# THE UNATTENDED LOOP (PRODUCTION / CRON DEPLOYMENT)
# ==============================================================================
# RRF is designed to survive LLM API timeouts and agent infinite loops by using
# POSIX process isolation and standard cron scheduling. The framework owns no 
# background schedulers; instead, the OS manages the loop.
#
# To deploy unattended, add the following two lines to the system crontab 
# (type `crontab -e` in the terminal):

# ------------------------------------------------------------------------------
# Line 1: The Watchdog (Runs every minute: * * * * *)
# ------------------------------------------------------------------------------
# * * * * * cd /path/to/rrf && python3 -m core.harness --watchdog >> logs/cron_watchdog.log 2>&1
#
# WHY: LLMs occasionally hang indefinitely or agents get stuck. The watchdog 
# checks harness.pid and reads the mtime (modification time) of log files. 
# According to harness.py, if logs are completely silent for >120 seconds 
# (STALL_SECS), it sends a SIGKILL to the whole process tree and clears the PID.

# ------------------------------------------------------------------------------
# Line 2: The Job Launcher (Runs every hour: 0 * * * *)
# ------------------------------------------------------------------------------
# 0 * * * * cd /path/to/rrf && python3 -m core.harness --env state_machine --tasks task_1_blue task_2_green --resume >> logs/cron_runner.log 2>&1
#
# WHY: The --resume flag is the magic here. 
# 1. It reads results.json and skips any tasks already solved.
# 2. For the task that was interrupted by the watchdog, it reads the structured 
#    trajectory.jsonl, replays the exact past payloads to rebuild the environment 
#    state, and lets the agent continue seamlessly.

# ------------------------------------------------------------------------------
# ⚠️ IMPORTANT CLEANUP WARNING
# ------------------------------------------------------------------------------
# Cron jobs run indefinitely at the system level. When finished testing 
# or using the harness, you must run `crontab -e` again and remove these lines.
# Otherwise, the machine will continue to wake up and attempt to run tasks, 
# which could result in unwanted LLM API charges.

# ==============================================================================
# HELPER COMMANDS
# ==============================================================================
# To monitor the health of the cron loop at any time:
# python3 -m core.harness --status
