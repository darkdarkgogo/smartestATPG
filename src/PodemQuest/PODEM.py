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

from .DAlgebra import D_Value
import math
from collections import Counter


class PODEM:
    """
    The PODEM class .

    """

    def __init__(
        self,
        circuit,
        output_file,
        rl_checkpoint_path=None,
        deepgate_checkpoint_path=None,
        rl_mode="train",
        backtrack_threshold=None,
        hard_fault_file=None,
    ):
        """
        Initializes a PODEM object.

        Args:
            circuit (Circuit): The circuit object representing the design.

        Returns:
            None
        """
        # Assign the circuit object to the PODEM object
        self.circuit = circuit
        self.output_file = output_file
        self.fault_is_activated = False

        # Initialize the list of gates with D/D' input and X output
        self.D_Frontier = []

        # fault gate and value

        self.fault_gate = None
        self.fault_value = None

        self.no_of_faults = self.circuit.faults.__len__()
        self.uncovered_faults = 0
        self.failures = 0
        self.fault_coverage = 0
        self.total_backtracks = 0
        self.current_fault_backtracks = 0
        self.total_backtrace_steps = 0
        self.current_fault_backtrace_steps = 0
        self.per_fault_metrics = []
        self.rl_agent = None
        self.rl_step_penalty = -0.01
        self.rl_backtrack_penalty = -0.1
        self.rl_success_reward = 1.0
        self.rl_failure_reward = -1.0
        self.rl_propagation_progress_reward = 0.02
        self.rl_propagation_blocked_penalty = -0.05
        self.rl_propagation_success_bonus = 0.05
        self.rl_checkpoint_path = rl_checkpoint_path
        self.deepgate_checkpoint_path = deepgate_checkpoint_path
        self.rl_mode = rl_mode
        self.backtrack_threshold = backtrack_threshold
        self.hard_fault_file = hard_fault_file
        self.hard_faults = []
        self.pending_propagation_step_idx = None
        self.pending_backtrace_step_idx = None
        self.active_backtrace_path = {}
        self.debug_rl_frontier = True
        self.debug_backtrack = True
        self.debug_backtrace = True

    def _format_gate_list(self, gates):
        if not gates:
            return "[]"
        return "[" + ", ".join(gate.outputpin for gate in gates) + "]"

    def init_rl_agent(self):
        from .DeepGateBridge import load_aligned_gate_embeddings
        from .RLGuidedPPO import RLGuidedPPOAgent

        gate_embedding_dim = load_aligned_gate_embeddings(
            self.circuit,
            self.deepgate_checkpoint_path,
        )
        self.rl_agent = RLGuidedPPOAgent(
            gate_embedding_dim=gate_embedding_dim,
            training=(self.rl_mode == "train"),
        )
        if self.rl_checkpoint_path:
            try:
                self.rl_agent.load(self.rl_checkpoint_path)
            except FileNotFoundError:
                pass

    def compute(self, algorithm="basic"):
        """
        Computes the PODEM using the specified algorithm.

        Args:
            algorithm (str): The algorithm to use. Possible values are "basic" and "advanced".
                             Defaults to "basic".

        Returns:
            None

        """

        self.circuit.calculate_SCOAP()
        self.total_backtracks = 0
        self.current_fault_backtracks = 0
        self.total_backtrace_steps = 0
        self.current_fault_backtrace_steps = 0
        self.per_fault_metrics = []
        self.hard_faults = []
        if algorithm == "basic":
            for fault in self.circuit.faults:
                self.init_PODEM()
                # Use the basic POem algorithm
                for PI in self.circuit.primary_input_gates:
                    PI.explored = False
                ret = self.basic_PODEM(fault)
                # if ret == True:
                #    print("Fault: ", fault)
                #    print("test vector: ", self.ret_success_vector())
                # else:
                #    print("Fault: ", fault)
                #    print("test vector: NOT FOUND ")
        elif algorithm in {"advanced", "backtrace_rl", "propagate_rl", "both_rl"}:
            use_backtrace_rl = algorithm in {"backtrace_rl", "both_rl"}
            use_propagate_rl = algorithm in {"propagate_rl", "both_rl"}
            use_any_rl = use_backtrace_rl or use_propagate_rl
            if use_any_rl and self.rl_agent is None:
                self.init_rl_agent()
            test_vectors = []  # Initialize an empty list to store the test vectors
            total_faults = len(self.circuit.faults)  # Total number of faults to process
            progress_threshold = max(1, total_faults // 20)  # Every 5% of total faults
            print(
                f"[PODEM] Starting {algorithm} mode: "
                f"total_faults={total_faults} "
                f"backtrace_rl={use_backtrace_rl} "
                f"propagate_rl={use_propagate_rl} "
                f"rl_mode={self.rl_mode}"
            )

            for idx, fault in enumerate(self.circuit.faults):
                self.current_fault_backtracks = 0
                self.current_fault_backtrace_steps = 0
                self.active_backtrace_path = {}
                print(
                    f"[PODEM] >>> Fault {idx + 1}/{total_faults}: "
                    f"{self.format_fault(fault)}"
                )
                fault_site = fault[0]
                self.fault_gate = self.circuit.gates[fault_site]
                self.fault_gate.faulty = True
                if fault[1] == 0:
                    self.fault_value = D_Value.ZERO
                    self.fault_gate.fault_value = D_Value.ZERO
                elif fault[1] == 1:
                    self.fault_value = D_Value.ONE
                    self.fault_gate.fault_value = D_Value.ONE

                self.init_PODEM()
                ret = self.advanced_PODEM(
                    use_backtrace_rl=use_backtrace_rl,
                    use_propagate_rl=use_propagate_rl,
                )
                self.fault_gate.faulty = False
                rl_update_metrics = None
                if use_any_rl and self.rl_mode == "train":
                    final_reward = (
                        self.rl_success_reward if ret else self.rl_failure_reward
                    ) - 0.05 * self.current_fault_backtracks
                    self.rl_agent.finish_episode(final_reward)
                    rl_update_metrics = self.rl_agent.update()
                    if rl_update_metrics is not None:
                        print(
                            "[RL] "
                            f"update={rl_update_metrics['update']} "
                            f"fault={self.format_fault(fault)} "
                            f"steps={rl_update_metrics['steps']} "
                            f"reward_sum={rl_update_metrics['reward_sum']:.4f} "
                            f"reward_last={rl_update_metrics['reward_last']:.4f} "
                            f"loss={rl_update_metrics['total_loss']:.4f} "
                            f"policy_loss={rl_update_metrics['policy_loss']:.4f} "
                            f"value_loss={rl_update_metrics['value_loss']:.4f} "
                            f"entropy={rl_update_metrics['entropy']:.4f} "
                            f"ratio_mean={rl_update_metrics['ratio_mean']:.4f} "
                            f"adv_mean={rl_update_metrics['adv_mean']:.4f} "
                            f"adv_std={rl_update_metrics['adv_std']:.4f}"
                        )
                self.per_fault_metrics.append(
                    {
                        "fault": self.format_fault(fault),
                        "backtracks": self.current_fault_backtracks,
                        "backtrace_steps": self.current_fault_backtrace_steps,
                        "detected": ret,
                    }
                )
                if (
                    self.backtrack_threshold is not None
                    and self.current_fault_backtracks > self.backtrack_threshold
                ):
                    self.hard_faults.append(fault)
                if ret == True:
                    self.uncovered_faults += 1
                    success_vector = self.ret_success_vector()  # Get the test vector
                    
                    success_vector = "".join(
                        ["0" if char == "X" else char for char in success_vector]
                    )
                    print(f"[PODEM] Fault detected. test_vector={success_vector}")
                    test_vectors.append(
                        str(self.uncovered_faults) + ": " + f"{success_vector}\n"
                    )
                else:
                    self.failures += 1
                    print("[PODEM] Fault not detected.")

                self.active_backtrace_path = {}

                # Print progress bar for every 5% completion
                print(
                    f"idx: {idx} / {total_faults}, "
                    f"fault: {self.format_fault(fault)}, "
                    f"#B-track: {self.current_fault_backtracks}, "
                    f"#B-trace: {self.current_fault_backtrace_steps}"
                )
                print(
                    f"[PODEM] <<< Fault summary: detected={ret} "
                    f"backtracks={self.current_fault_backtracks} "
                    f"backtrace_steps={self.current_fault_backtrace_steps}"
                )
                if (idx + 1) % progress_threshold == 0 or idx == total_faults - 1:
                    percentage_done = (idx + 1) / total_faults * 100
                    print(f"Progress: {percentage_done:.2f}% done")


            # Write the entire list to the file at once
            header_pin_names = """* Test pattern file
            * generated by PodemQuest"""

            with open(self.output_file, "w") as f:
                f.write(header_pin_names + "\n")
                f.writelines(test_vectors)
            if self.hard_fault_file and self.backtrack_threshold is not None:
                with open(self.hard_fault_file, "w") as f:
                    for fault_site, stuck_at in self.hard_faults:
                        f.write(f"{fault_site}\n")
                        f.write(f"{stuck_at}\n")
            if use_any_rl and self.rl_mode == "train" and self.rl_checkpoint_path:
                self.rl_agent.save(self.rl_checkpoint_path)
            print(
                f"[PODEM] Finished {algorithm} mode: "
                f"detected_faults={self.uncovered_faults} failures={self.failures} "
                f"output_file={self.output_file}"
            )

        return

    def format_fault(self, fault):
        stuck_at_value = f"sa{fault[1]}"
        return f"{fault[0]} {stuck_at_value}"


    def init_PODEM(self):
        """
        Initializes the output of each gate to X.

        This function iterates through all the gates in the circuit and sets their output to X.
        """
        self.fault_is_activated = False
        self.pending_propagation_step_idx = None
        self.pending_backtrace_step_idx = None
        for gate in self.circuit.gates.values():
            # Set the output of each gate to X
            gate.value = D_Value.X

        return

    def imply_all(self):  # todo: check if needed
        for PI in self.Primary_Inputs:
            self.imply(PI)

        return

    def imply(self, _input_gate):
        """
        Propagates a _input_gate's value to all parts of the circuit that it affects.

        This function starts from the primary input, simulates the gate, and recursively calls itself on the next gates.

        Args:
            primary_input (Gate): The primary input gate.

        Returns:
            None
        """
        initial_output_value = _input_gate.value
        _input_gate.evaluate()

        ## Simulate the gate # todo: check if needed
        # self.simulate_gate(next_gate)

        if (
            initial_output_value == _input_gate.value
            and _input_gate.type != "input_pin"
        ):
            return

        # Iterate over all output gates connected to the primary input
        for next_gate in _input_gate.output_gates:
            self.imply(next_gate)

    def simulate_gate(self, gate):
        """
        Simulates a gate and recursively simulates its previous gates.

        This function is called to simulate a gate and its previous gates.

        This function is called recursively until the gate has been simulated.

        This function is a helper function for justification.

        Args:
            gate (Gate): The gate to be simulated.
        """
        # Break condition: return if the gate has already been simulated
        if gate.value != D_Value.X:
            return

        # Make sure that the gate's inputs have are available
        # by makeing sure the previous gates have been simulated

        for previous_gate in gate.input_gates:
            self.simulate_gate(previous_gate)

        # evaluate the gate
        gate.evaluate()

        return

    def backtrace(self, objective_gate, objective_value):
        """
        Traverse upwards from the objective gate to find the primary input gate that affects the objective gate.
        It tracks the inversion parity along the way.

        Then, it finds the primary input gate that affects the objective gate. If the inversion parity is odd, it inverts
        the objective value.
        Args:
            objective_gate (Gate): The gate that the primary input gate is affecting.
            objective_value (D_Value): The value of the objective gate.

        Returns:
            tuple: A tuple containing the primary input gate that affects the objective gate and a boolean
                   indicating if the objective value is D or D'.
        """
        # Initialize variables
        target_PI = objective_gate
        target_PI_value = None
        inversion_parity = target_PI.inversion_parity

        # Traverse upwards from the objective gate
        while target_PI.type != "input_pin":

            # Find the previous gate with X value
            for previous_gate in target_PI.input_gates:
                if previous_gate.value == D_Value.X:
                    target_PI = previous_gate
                    break

            # Update the inversion parity
            inversion_parity += target_PI.inversion_parity

        # Determine the target primary input value
        if inversion_parity % 2 == 1:
            if objective_value == D_Value.ONE:
                target_PI_value = D_Value.ZERO
            elif objective_value == D_Value.ZERO:
                target_PI_value = D_Value.ONE
        else:
            target_PI_value = objective_value

        # Return the target primary input gate and a boolean indicating if the objective value is D or D'
        return target_PI, target_PI_value

    def check_error_at_primary_outputs(self):
        """
        Checks if there is an error at the primary outputs of the circuit.

        This function iterates through the primary output gates and checks if any of them have a value
        of D or D'. If such a gate is found, it returns True, indicating that there is an error.

        Returns:
            bool: True if there is an error at the primary outputs, False otherwise.
        """
        # Iterate through the primary output gates
        for output_gate in self.circuit.primary_output_gates:
            # Check if the gate has a value of D or D'
            if output_gate.value == D_Value.D or output_gate.value == D_Value.D_PRIME:
                # If an error is found, return True
                return True

        # If no error is found, return False
        return False

    def ret_success_vector(self):
        """
        Returns the test vector for the circuit by iterating through the primary input gates
        and appending their values to the test vector list.

        Returns:
            list: The test vector for the circuit.
        """
        # Initialize an empty list to store the test vector
        test_vector = ""

        # Iterate through the primary input gates
        for PI in self.circuit.primary_input_gates:
            # Append the value of each primary input gate to the test vector
            test_vector += str(PI.value.value[0])

        # Return the test vector
        return test_vector

    def check_D_in_circuit(self):
        """
        Check if the circuit contains a gate with D or D' value. If so, check for an X path.

        This function iterates through all the gates in the circuit and checks if any gate has a value of D or D'.

        Returns:
            bool: True if a gate with D or D' value is found, False otherwise.
        """
        # Iterate through all the gates in the circuit
        for gate in self.circuit.gates.values():
            # Check if the gate has a value of D or D'
            if gate.value == D_Value.D or gate.value == D_Value.D_PRIME:
                # If a gate with D or D' value is found, check for an X path
                for output_gate in gate.output_gates:
                    if self.check_X_path(output_gate):
                        return True

        # If no gate with D or D' value is found, return False
        return False

    def check_X_path(self, gate):
        """
        Check if there is an X path from the given gate to an output pin.

        Args:
            gate (Gate): The gate to start the search from.

        Returns:
            bool: True if there is an X path, False otherwise.
        """
        # Base case: If the gate is an output pin, return True
        if gate.type == "output_pin":
            return True

        # Recursive case: If the gate has an X value and there is an X path from one of its output gates, return True
        if gate.value == D_Value.X:
            for output_gate in gate.output_gates:
                if self.check_X_path(output_gate):
                    return True

        # If no X path is found, return False
        return False

    def basic_PODEM(self, fault):

        self.activate_fault(fault)

        # While PI Branch-and-bound value possible
        for primary_input in self.circuit.primary_input_gates:
            if primary_input.explored:
                continue
            # Get a new PI value
            for value in [D_Value.ZERO, D_Value.ONE]:

                primary_input.explored = True
                # Imply new PI value
                primary_input.value = value
                self.imply(primary_input)
                # If error at a PO
                # SUCCESS; Exit;
                # self.circuit.print_circuit()
                if self.check_error_at_primary_outputs():
                    return True
                else:
                    if self.check_D_in_circuit():
                        break

        return False, ""

    def generate_d_frontier(self):
        """
        Generate the D frontier of the circuit.

        The D frontier is a list of gates that are relevant to the fault detection process.
        These gates have input gates with a value of D or D' and have an X path from
        one of their output gates.

        Returns:
            None
        """
        # Initialize the D frontier list
        self.D_Frontier = []

        # Iterate through all the gates in the circuit
        for gate in self.circuit.gates.values():
            # Check if the gate has an X value
            if gate.value == D_Value.X:
                # Iterate through the input gates of the gate
                for input_gate in gate.input_gates:
                    # Check if the input gate has a value of D or D'
                    if (
                        input_gate.value == D_Value.D
                        or input_gate.value == D_Value.D_PRIME
                    ):
                        # If there is an X path from one of the gate's output gates, add the gate to the D frontier
                        if self.check_X_path(gate):
                            self.D_Frontier.append(gate)

                        # Break out of the loop after the first relevant input gate is found
                        break
        # Return the D frontier
        return

    def activate_fault(self, fault):
        """
        Activate the specified fault in the circuit.

        Args:
            fault (Tuple): A tuple containing the fault site and fault type.

        Returns:
            None
        """
        # Extract relevant information from the fault tuple
        fault_site = fault[0]
        faulty_gate = self.circuit.gates[fault_site]
        faulty_gate.faulty = True

        # Determine the fault value based on the fault type
        if fault[1] == 0:
            fault_value = D_Value.ONE
            faulty_gate.fault_value = D_Value.D
        elif fault[1] == 1:
            fault_value = D_Value.ZERO
            faulty_gate.fault_value = D_Value.D_PRIME

        # Backtrace to determine the target primary input and its value
        target_primary_input, target_primary_input_value = self.backtrace(
            faulty_gate, fault_value
        )

        # Imply the target primary input value
        target_primary_input.value = target_primary_input_value
        self.imply(target_primary_input)
        target_primary_input.explored = True

        return

    def get_easiest_to_satisfy_gate(self, objective_gate, objective_value):
        """
        Find the input gate with the smallest CC0 or CC1 value, depending on the objective value.

        Args:
            objective_gate (Gate): The gate for which we want to find the easiest gate to satisfy.
            objective_value (D_Value): The value we want to satisfy.

        Returns:
            Gate: The input gate with the smallest CC0 or CC1 value.
        """
        easiest_gate = None
        easiest_value = math.inf  # Initialize with an impossible value

        # Iterate over all input gates
        for gate in objective_gate.input_gates:
            # Check if the gate is not set and the value is X
            if gate.value == D_Value.X:
                # If the objective value is ZERO, check if the CC0 value is smaller than the current best
                if objective_value == D_Value.ZERO:
                    if gate.CC0 < easiest_value:
                        easiest_gate = gate
                        easiest_value = gate.CC0

                # If the objective value is ONE, check if the CC1 value is smaller than the current best
                elif objective_value == D_Value.ONE:
                    if gate.CC1 < easiest_value:
                        easiest_gate = gate
                        easiest_value = gate.CC1

        # Return the easiest gate
        return easiest_gate

    def get_hardest_to_satisfy_gate(self, objective_gate, objective_value):
        """
        Find the input gate with the largest CC0 or CC1 value, depending on the objective value.

        Args:
            objective_gate (Gate): The gate for which we want to find the hardest gate to satisfy.
            objective_value (D_Value): The value we want to satisfy.

        Returns:
            Gate: The input gate with the largest CC0 or CC1 value.
        """
        hardest_gate = None  # The gate with the largest CC0 or CC1 value
        hardest_value = -math.inf  # The largest CC0 or CC1 value

        # Iterate over all input gates
        for gate in objective_gate.input_gates:
            # Check if the gate is not set and the value is X
            if gate.value == D_Value.X:
                # If the objective value is ZERO, check if the CC0 value is larger than the current hardest
                if objective_value == D_Value.ZERO:
                    if gate.CC0 > hardest_value:
                        hardest_gate = gate
                        hardest_value = gate.CC0

                # If the objective value is ONE, check if the CC1 value is larger than the current hardest
                elif objective_value == D_Value.ONE:
                    if gate.CC1 > hardest_value:
                        hardest_gate = gate
                        hardest_value = gate.CC1

        # Return the hardest gate
        return hardest_gate

    def oppositeVal(self, value):
        if value == D_Value.ZERO:
            return D_Value.ONE
        elif value == D_Value.ONE:
            return D_Value.ZERO

    def get_next_branch_frontiers(self, source_gate):
        """
        Determine the next allowed propagation frontier set after an imply.

        - If the selected gate is still in the D-frontier, keep selecting it.
        - Otherwise, follow only the propagated D/D' branches forward.
        - The first X gate on each live branch becomes the next frontier.
        """
        if source_gate is None:
            return None
        if source_gate in self.D_Frontier:
            return [source_gate]

        next_frontiers = []
        visited = set()
        stack = list(source_gate.output_gates)

        while stack:
            gate = stack.pop()
            if gate.id in visited:
                continue
            visited.add(gate.id)

            if gate.value == D_Value.D or gate.value == D_Value.D_PRIME:
                stack.extend(gate.output_gates)
            elif gate.value == D_Value.X:
                next_frontiers.append(gate)

        return next_frontiers

    def get_xor_propagation_objective(self, gate):
        """
        Build a propagation objective for XOR/XNOR gates.

        For 2-input XOR/XNOR propagation we use a fixed heuristic on the
        off-path input: try 0 first, then rely on the normal PI backtrack
        path to try 1 if needed.
        """
        x_inputs = [input_gate for input_gate in gate.input_gates if input_gate.value == D_Value.X]
        if not x_inputs:
            return None, None
        return x_inputs[0], D_Value.ZERO

    def _is_one_like_value(self, value):
        return value == D_Value.ONE or value == D_Value.D

    def get_xor_xnor_backtrace_choice(self, gate, objective_value):
        """
        Choose the next backtrace input/value for a 2-input XOR/XNOR gate.

        Heuristic:
        - if the sibling input is known, derive the current X input directly
        - if the sibling input is still X, try the first canonical assignment
          and let normal PI backtrack explore the alternate assignment later
        """
        candidate_gates = [input_gate for input_gate in gate.input_gates if input_gate.value == D_Value.X]
        if not candidate_gates:
            return None, None

        current_gate = candidate_gates[0]
        sibling_gate = None
        for input_gate in gate.input_gates:
            if input_gate.id != current_gate.id:
                sibling_gate = input_gate
                break

        if sibling_gate is not None and sibling_gate.value != D_Value.X:
            sibling_is_one_like = self._is_one_like_value(sibling_gate.value)
            if gate.type == "XOR":
                if sibling_is_one_like:
                    return current_gate, self.oppositeVal(objective_value)
                return current_gate, objective_value
            if gate.type == "XNOR":
                if sibling_is_one_like:
                    return current_gate, objective_value
                return current_gate, self.oppositeVal(objective_value)

        return current_gate, objective_value

    def get_objective(self, use_propagate_rl=False, allowed_frontiers=None):
        """
        This method determines the objective gate and its value based on the current state of the circuit.

        Returns:
            tuple: A tuple containing the objective gate and its value. If the fault is not activated or if the fault gate value is ONE or ZERO, then None is returned.
        """

        # Check if the fault is activated
        if (
            self.fault_gate.value == D_Value.D
            or self.fault_gate.value == D_Value.D_PRIME
        ):
            self.fault_is_activated = True

        # If the fault is not activated, check if the fault gate value is ONE or ZERO
        # (this indicates a fault that cannot be activated)
        if not self.fault_is_activated:
            if (
                self.fault_gate.value == D_Value.ONE
                or self.fault_gate.value == D_Value.ZERO
            ):
                return None, None, None

            # Return the fault gate and its opposite value
            return self.fault_gate, self.oppositeVal(self.fault_value), None

        else:

            # Generate the D frontier
            self.generate_d_frontier()

            candidate_frontiers = self.D_Frontier
            if allowed_frontiers is not None:
                allowed_ids = {gate.id for gate in allowed_frontiers}
                candidate_frontiers = [
                    gate for gate in self.D_Frontier if gate.id in allowed_ids
                ]

            if use_propagate_rl and self.debug_rl_frontier:
                print(
                    "[RL][frontier] "
                    f"all={self._format_gate_list(self.D_Frontier)} "
                    f"allowed={self._format_gate_list(candidate_frontiers)}"
                )

            # If the D frontier is empty, return None
            # (there is no way to uncover the fault)
            if len(candidate_frontiers) == 0:
                return None, None, None

            # Find the gate in the D frontier with the smallest CCb value
            if use_propagate_rl and len(candidate_frontiers) > 1:
                g = self.rl_agent.select_propagation_action(candidate_frontiers)
                self.pending_propagation_step_idx = self.rl_agent.last_selected_step_idx
                self.rl_agent.add_reward(self.rl_step_penalty)
            else:
                g = min(candidate_frontiers, key=lambda gate: gate.CCb)
                self.pending_propagation_step_idx = None

            if use_propagate_rl and self.debug_rl_frontier:
                print(f"[RL][frontier] selected={g.outputpin}")

            objective_gate = None
            objective_value = None
            # if g.type in {"XOR", "XNOR"}:
            #     objective_gate, objective_value = self.get_xor_propagation_objective(g)
            # else:
            # Find the first input gate with X value
            for input_gate in g.input_gates:
                if use_propagate_rl and self.debug_rl_frontier:
                    print("[RL][frontier_input] input_gate.outputpin", input_gate.outputpin)    
                if input_gate.value == D_Value.X:
                    objective_gate = input_gate
                    objective_value = g.non_controlling_value
                    break

        # Return the objective gate, its value, and the selected propagation gate
        return objective_gate, objective_value, g

    def check_imply_gate(self, gate, value):

        if value == D_Value.ONE:
            if gate.type == "OR" or gate.type == "NAND":
                return False
            else:
                return True

        elif value == D_Value.ZERO:
            if gate.type == "AND" or gate.type == "NOR":
                return False
            else:
                return True

    def backtrace_advanced(self, objective_gate, objective_value):
        """
        Traverse backward from the objective gate to find the primary input that affects the objective gate.
        It tracks the inversion parity along the way to determine the primary input value.

        Args:
            objective_gate (Gate): The gate that the primary input gate is affecting.
            objective_value (D_Value): The value to be set to the objective gate.

        Returns:
            tuple: A tuple containing the primary input gate that affects the objective gate and its value.
        """
        # Initialize variables
        target_PI = objective_gate
        target_PI_value = objective_value

        # Traverse backward from the objective gate
        while target_PI.type != "input_pin":
            self.current_fault_backtrace_steps += 1
            self.total_backtrace_steps += 1

            # If the target_PI has an inversion parity, flip the target_PI_value
            if target_PI.inversion_parity:
                target_PI_value = self.oppositeVal(target_PI_value)

            # if target_PI.type in {"XOR", "XNOR"} and len(target_PI.input_gates) == 2:
            #     target_PI, target_PI_value = self.get_xor_xnor_backtrace_choice(
            #         target_PI, target_PI_value
            #     )
            if self.check_imply_gate(target_PI, target_PI_value):
                target_PI = self.get_hardest_to_satisfy_gate(
                    objective_gate, objective_value
                )
            else:
                target_PI = self.get_easiest_to_satisfy_gate(
                    objective_gate, objective_value
                )

            # Recursively call the function to traverse backward
            target_PI, target_PI_value = self.backtrace_advanced(
                target_PI, target_PI_value
            )

        # Return the target primary input gate and value
        return target_PI, target_PI_value

    def backtrace_rl(self, objective_gate, objective_value):
        target_gate = objective_gate
        target_value = objective_value
        self.pending_backtrace_step_idx = None

        while target_gate.type != "input_pin":
            self.current_fault_backtrace_steps += 1
            self.total_backtrace_steps += 1

            if self.debug_backtrace:
                print("[rl][backtrace] backtracegate, val", target_gate.outputpin, target_gate.value)

            if target_gate.inversion_parity:
                target_value = self.oppositeVal(target_value)

            # if target_gate.type in {"XOR", "XNOR"} and len(target_gate.input_gates) == 2:
            #     target_gate, target_value = self.get_xor_xnor_backtrace_choice(
            #         target_gate, target_value
            #     )
            #     if target_gate is None:
            #         break
            # else:
            decision_gate = target_gate
            candidate_gates = [
                gate for gate in target_gate.input_gates if gate.value == D_Value.X
            ]
            if not candidate_gates:
                self.active_backtrace_path.pop(decision_gate.outputpin, None)
                break

            preferred_input_pin = self.active_backtrace_path.get(
                decision_gate.outputpin
            )
            chosen_gate = None
            if preferred_input_pin is not None:
                if self.debug_backtrace:
                    print("preferred input", preferred_input_pin)
                for gate in candidate_gates:
                    if gate.outputpin == preferred_input_pin:
                        chosen_gate = gate
                        break
                if chosen_gate is None:
                    self.active_backtrace_path.pop(decision_gate.outputpin, None)

            if chosen_gate is not None:
                target_gate = chosen_gate
            elif len(candidate_gates) == 1:
                target_gate = candidate_gates[0]
            else:
                target_gate = self.rl_agent.select_backtrace_action(
                    decision_gate, candidate_gates
                )
                self.pending_backtrace_step_idx = self.rl_agent.last_selected_step_idx
                self.rl_agent.add_reward(self.rl_step_penalty)

            self.active_backtrace_path[decision_gate.outputpin] = target_gate.outputpin

        return target_gate, target_value

    def advanced_PODEM(
        self,
        use_backtrace_rl=False,
        use_propagate_rl=False,
        allowed_frontiers=None,
    ):
        """
        Recursively attempts to find a test vector that satisfies all the primary outputs of the circuit.

        Returns:
            bool: True if a test vector is found, False other
            wise.
        """
        # Check if there is an error at the primary outputs
        if self.check_error_at_primary_outputs():
            return True

        # Get the objective gate and its value
        (
            objective_gate,
            objective_value,
            selected_frontier_gate,
        ) = self.get_objective(
            use_propagate_rl=use_propagate_rl,
            allowed_frontiers=allowed_frontiers,
        )

        # If no objective gate is found, return False
        # It is not possible to find a test vector that uncovers the fault
        if objective_gate is None:
            return False

        # Backtrace to find the primary input that affects the objective gate
        if use_backtrace_rl:
            target_PI, target_PI_value = self.backtrace_rl(
                objective_gate, objective_value
            )
        else:
            target_PI, target_PI_value = self.backtrace_advanced(
                objective_gate, objective_value
            )

        # Set the value of the target primary input
        target_PI.value = target_PI_value

        # Imply the value to the target primary input
        self.imply(target_PI)
        if self.debug_backtrack:
            print("[imply PI]target_PI, target_PI.val", target_PI.outputpin, target_PI.value)

        if (
            use_backtrace_rl
            and objective_gate is not None
            and objective_gate.value != D_Value.X
        ):
            self.active_backtrace_path.pop(objective_gate.outputpin, None)

        next_allowed_frontiers = None

        if (
            use_propagate_rl
            and self.rl_agent is not None
            and self.pending_propagation_step_idx is not None
        ):
            self.generate_d_frontier()
            if self.check_error_at_primary_outputs():
                self.rl_agent.add_reward_to_step(
                    self.pending_propagation_step_idx,
                    self.rl_propagation_success_bonus,
                )
            elif len(self.D_Frontier) > 0:
                self.rl_agent.add_reward_to_step(
                    self.pending_propagation_step_idx,
                    self.rl_propagation_progress_reward,
                )
            else:
                self.rl_agent.add_reward_to_step(
                    self.pending_propagation_step_idx,
                    self.rl_propagation_blocked_penalty,
                )
            if use_propagate_rl and selected_frontier_gate is not None:
                next_allowed_frontiers = self.get_next_branch_frontiers(
                    selected_frontier_gate
                )
                if self.debug_rl_frontier:
                    print(
                        "[RL][frontier] "
                        f"next_from={selected_frontier_gate.outputpin} "
                        f"next_branch={self._format_gate_list(next_allowed_frontiers)}"
                    )
            self.pending_propagation_step_idx = None
        elif use_propagate_rl and selected_frontier_gate is not None:
            self.generate_d_frontier()
            next_allowed_frontiers = self.get_next_branch_frontiers(
                selected_frontier_gate
            )
            if self.debug_rl_frontier:
                print(
                    "[RL][frontier] "
                    f"next_from={selected_frontier_gate.outputpin} "
                    f"next_branch={self._format_gate_list(next_allowed_frontiers)}"
                )

        # Recursively call advanced_PODEM
        if self.advanced_PODEM(
            use_backtrace_rl=use_backtrace_rl,
            use_propagate_rl=use_propagate_rl,
            allowed_frontiers=next_allowed_frontiers,
        ):
            return True

        # Count one backtrack when PODEM flips the current PI assignment
        # after the first recursive branch fails.
        self.current_fault_backtracks += 1
        self.total_backtracks += 1
        if use_backtrace_rl and self.rl_agent is not None:
            self.rl_agent.add_reward_to_step(
                self.pending_backtrace_step_idx, self.rl_backtrack_penalty
            )
        target_PI_value = self.oppositeVal(target_PI_value)
        target_PI.value = target_PI_value
        
        self.imply(target_PI)

        if self.debug_backtrack:
            print("[backtrack] backtrack targetPI outputpin val", target_PI.outputpin, target_PI.value)
        if use_propagate_rl and self.debug_rl_frontier:
            print("[frontier] backtrack_reset=all_frontiers")

        self.generate_d_frontier()
        next_allowed_frontiers = None
        if use_propagate_rl and selected_frontier_gate is not None:
            next_allowed_frontiers = self.get_next_branch_frontiers(
                selected_frontier_gate
            )
        if self.advanced_PODEM(
            use_backtrace_rl=use_backtrace_rl,
            use_propagate_rl=use_propagate_rl,
            allowed_frontiers=next_allowed_frontiers,
        ):
            return True

        target_PI.value = D_Value.X
        self.imply(target_PI)

        return False

    def report(self):
        """
        Generates a comprehensive report on the fault coverage, uncovered faults, and failures after running the PODEM algorithm.

        This method summarizes the results of the PODEM algorithm and calculates the fault coverage percentage.

        Returns:
            str: A well-structured report as a string.
        """
        # Calculate fault coverage percentage
        total_faults = self.no_of_faults
        if total_faults == 0:
            self.fault_coverage = 0
        else:
            self.fault_coverage = (self.uncovered_faults / total_faults) * 100
        undetected_fault_percentage = (
            (self.failures / total_faults) * 100 if total_faults else 0
        )

        # Gather statistics for the report
        total_cells = len(self.circuit.gates)
        gate_types = Counter([gate.type for gate in self.circuit.gates.values()])

        # Generate the report string
        report_str = f"""

        Total Faults Tested     : {total_faults}
        Uncovered Faults        : {self.uncovered_faults}
        Undetected Faults       : {self.failures}
        UFP                     : {undetected_fault_percentage:.2f}%
        Fault Coverage          : {self.fault_coverage:.2f}%
        #B-track                : {self.total_backtracks}
        #B-trace                : {self.total_backtrace_steps}
                                  
        ================== Circuit Details ==================
        Total Cells             : {total_cells}
        Gate Type Breakdown     :
"""

        # Add gate types breakdown to the report string
        for gate_type, count in gate_types.items():
            report_str += f"                                  {gate_type}: {count}\n"

        report_str += "\n        ================= Metrics Per Fault =================\n"
        for fault_stat in self.per_fault_metrics:
            detection_status = "detected" if fault_stat["detected"] else "failed"
            report_str += (
                "                                  "
                f"{fault_stat['fault']}: "
                f"#B-track={fault_stat['backtracks']}, "
                f"#B-trace={fault_stat['backtrace_steps']} "
                f"({detection_status})\n"
            )

        return report_str
