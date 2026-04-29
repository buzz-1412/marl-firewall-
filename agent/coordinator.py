from .dqn_agent import DQNAgentModule
from .action_decoder import ActionDecoder
from .action_mapper import ActionMapper
from .agent2_behavioral import BehavioralAgent
from .agent3_protocol import ProtocolAgent

class Coordinator:
    """
    MARL Coordinator (Layer 3).
    Fuses proposals from Behavioral (Agent 2) and Protocol (Agent 3) agents.
    """
    def __init__(self, use_marl=True):
        self.use_marl = use_marl
        self.action_mapper = ActionMapper()
        self.decoder = ActionDecoder()
        
        if use_marl:
            self.agent_beh = BehavioralAgent()
            self.agent_proto = ProtocolAgent()
        else:
            # Single-agent legacy support
            self.decision_module = DQNAgentModule(13, 12)

    def load_weights(self, path_beh, path_proto=None):
        import torch
        if self.use_marl:
            self.agent_beh.policy_net.load_state_dict(torch.load(path_beh))
            if path_proto:
                self.agent_proto.policy_net.load_state_dict(torch.load(path_proto))
        else:
            self.decision_module.policy_net.load_state_dict(torch.load(path_beh))

    def get_action(self, state, epsilon):
        if not self.use_marl:
            # --- Graduated 3-Level Action Masking (Legacy) ---
            load, proto_shift, proto_dominance = state[5], state[11], state[12]
            is_alert = (load > 15.0) or (proto_shift > 0.05) or (proto_dominance > 0.20)
            is_urgent = (load > 20.0) or (proto_shift > 0.08) or (proto_dominance > 0.35)
            
            mask = [False] * 12
            if is_urgent: mask = [True] * 12
            elif is_alert:
                for i in range(9): mask[i] = True
            else:
                for i in range(6): mask[i] = True
                
            action_idx = self.decision_module.select_action(state, epsilon, mask=mask)
            structured_action = self.decoder.decode(action_idx)
            return action_idx, structured_action

        # --- NEW PROPOSAL-BASED FUSION LOGIC ---
        state_beh = self.agent_beh.get_local_state(state)
        state_proto = self.agent_proto.get_local_state(state)
        
        # 1. Independent proposals
        agg_level = self.agent_beh.select_action(state_beh, epsilon)
        target = self.agent_proto.select_action(state_proto, epsilon)
        
        # Extract features for override logic
        pps = state[0]
        load = state[5]
        proto_shift = state[11]
        proto_dominance = state[12]
        
        final_level = agg_level
        final_target = target
        
        # A. Hardened Benign Safety Override
        # If PPS is below 5000 (Benign baseline) OR the protocol signals are weak, force 0.
        is_quiet = (pps < 5050 and load < 25.0)
        is_uniform = (proto_shift < 0.2 and proto_dominance < 0.25)
        
        if is_quiet or (is_uniform and load < 20.0):
            final_level = 0 # Forced safety transparency
            final_target = 0 # ALL
        
        # B. Confidence-Based Scaling & MARL Negotiation
        # If Agent 3 is unsure (Target ALL) but Agent 2 wants high intensity,
        # we cap it at level 1 to prevent blind saturation.
        # EXCEPTION: If LOAD is high (> 60%), we LIFT the cap (Survival Over Precision).
        is_urgent_load = (load > 60.0)
        
        if final_target == 0 and final_level > 1 and not is_urgent_load:
            final_level = 1
            
        # If Agent 3 is confident (Strong Protocol Shift) OR we are in URGENT mode,
        # allow Agent 2 to reach high levels for maximum defense.
        if (proto_shift > 0.4 or is_urgent_load) and final_target != 0:
            if final_level < 4:
                # Force-boost intensity if we are getting overwhelmed (L2 if normal, L4 if urgent)
                final_level = max(final_level, 2) if not is_urgent_load else 4

        structured_action = {
            "throttle_level": final_level,
            "protocol_target": final_target
        }
        
        # C. Logging (Periodic for training visibility)
        if hasattr(self, 'log_count'):
            self.log_count += 1
            if self.log_count % 50 == 0:
                print(f"[FUSION] BehProp={agg_level} ProtoProp={target} | Final={final_level} Target={final_target} (PPS={pps:.0f})")
        else:
            self.log_count = 0

        # Map back to unified action index [0..14]
        action_idx = final_level * 3 + final_target
        
        return action_idx, structured_action
