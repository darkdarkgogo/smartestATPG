# Apache License
# Version 2.0, January 2004
# http://www.apache.org/licenses/

# Copyright (c) 2024, Youssef Kandil (youssefkandil@aucegypt.edu) 
#                     Mohamed Shalan (mshalan@aucegypt.edu)
# 
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

#!/usr/bin/env python3

import argparse
import os
import time
from .PODEM import PODEM
from .Circuit import Circuit


def main():
    # Initialize the argument parser
    parser = argparse.ArgumentParser(description="Run PODEM on a specified input file.")

    # Add input, output, and report file arguments
    parser.add_argument(
        "-i",
        "--input_file",
        type=str,
        required=True,
        help="The input file to be processed by PODEM",
    )
    parser.add_argument(
        "-o",
        "--output_file",
        type=str,
        required=True,
        help="The output file to save the PODEM report",
    )
    parser.add_argument(
        "-r",
        "--report_file",
        type=str,
        help="The file to save the detailed PODEM report",
        default=None,
    )
    parser.add_argument(
        "-f",
        "--fault_file",
        type=str,
        default=None,
        help="Optional fault list file. If provided, only these faults are used.",
    )
    parser.add_argument(
        "-a",
        "--algorithm",
        type=str,
        default="advanced",
        choices=["basic", "advanced", "backtrace_rl", "propagate_rl", "both_rl"],
        help="Select the PODEM search policy.",
    )
    parser.add_argument(
        "--rl_checkpoint",
        type=str,
        default=None,
        help="Optional checkpoint path for the RL-guided PODEM prototype.",
    )
    parser.add_argument(
        "--deepgate_checkpoint",
        type=str,
        default=None,
        help="Checkpoint path for the fixed DeepGate gate embeddings used by RL mode.",
    )
    parser.add_argument(
        "--rl_mode",
        type=str,
        default="train",
        choices=["train", "infer"],
        help="Whether RL-guided PODEM should keep training or run inference only.",
    )
    parser.add_argument(
        "--backtrack_threshold",
        type=int,
        default=None,
        help="Optional backtrack threshold used to export hard faults.",
    )
    parser.add_argument(
        "--hard_fault_file",
        type=str,
        default=None,
        help="Optional output file for faults whose backtracks exceed the threshold.",
    )

    ## Parse arguments
    args = parser.parse_args()
    input_file = args.input_file
    output_file = args.output_file
    report_file = args.report_file
    fault_file = args.fault_file
    algorithm = args.algorithm
    rl_checkpoint = args.rl_checkpoint
    deepgate_checkpoint = args.deepgate_checkpoint
    rl_mode = args.rl_mode
    backtrack_threshold = args.backtrack_threshold
    hard_fault_file = args.hard_fault_file
    if rl_checkpoint:
        rl_checkpoint = os.path.abspath(rl_checkpoint)
    if deepgate_checkpoint:
        deepgate_checkpoint = os.path.abspath(deepgate_checkpoint)
    if hard_fault_file:
        hard_fault_file = os.path.abspath(hard_fault_file)

    # Create Circuit object from the input file
    circuit = Circuit(input_file, fault_file=fault_file)

    # Create PODEM agent and pass the circuit
    podem_agent = PODEM(
        circuit=circuit,
        output_file=output_file,
        rl_checkpoint_path=rl_checkpoint,
        deepgate_checkpoint_path=deepgate_checkpoint,
        rl_mode=rl_mode,
        backtrack_threshold=backtrack_threshold,
        hard_fault_file=hard_fault_file,
    )

    # Start timing the PODEM computation
    start_time = time.time()

    # Compute the PODEM algorithm
    podem_agent.compute(algorithm=algorithm)

    # End timing
    end_time = time.time()

    # Calculate total time taken
    total_time = end_time - start_time

    # Generate the PODEM report
    report = podem_agent.report()

    # Combine time taken with the report
    combined_report = f"""
    ================== PODEM Fault Coverage Report ==================

        {report.strip()}

    ------------------------------------------------------------------
    Total Time Taken: {total_time:.4f} seconds

    ==================================================================
    """

    # Optionally print the report to the console
    # print(combined_report)

    # If a report file is specified, write the detailed report to it
    if report_file:
        with open(report_file, "w") as f:
            f.write(combined_report)


if __name__ == "__main__":
    main()
