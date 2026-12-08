import os
import math

def get_frame_idx(path):
    """
    Extract the frame number from a path.
    For the format .../339_2_dino_people.jpg, extract 339.
    """
    try:
        if not path:
            return -1
            
        # 1. Get the filename: '339_2_dino_people.jpg'
        filename = path.split('/')[-1]
        
        # 2. Remove the extension: '339_2_dino_people'
        name_no_ext = filename.split('.')[0]
        
        # 3. Split on underscores and take the first element: ['339', '2', 'dino', 'people'] -> '339'
        # Note: the index was changed to [0].
        frame_str = name_no_ext.split('_')[0]
        
        return int(frame_str)
    except Exception as e:
        # print(f"Failed to parse the frame number: {path}, {e}")
        return -1

class TrackState:
    """
    Tracking state with competing candidate sequences.
    Maintain multiple possible identity sequences with time-based expiration (TTL).
    """
    def __init__(self, action, patience=10, max_queues=20, max_gap=30, memory_manager=None):
        self.anchor_path = None      
        self.candidates = []         
        self.max_queues = max_queues 
        self.action = action
        self.memory_manager = memory_manager
        
        # Maximum allowed gap in frames.
        # A candidate expires when the current frame minus its last frame exceeds max_gap.
        self.max_gap = max_gap 

    @property
    def is_tracking(self):
        return self.anchor_path is not None

    @property
    def patience(self):
        """Calculate the dynamic patience value (unchanged)."""
        _, current_len = self.get_anchor_info()
        if current_len < 1: return 1
        raw_patience = math.sqrt(current_len)
        val = int(round(raw_patience))
        return max(2, min(val, 10))
    
    def initialize(self, path):
        if path and os.path.exists(path):
            self.anchor_path = path
            self.candidates = []

    def confirm_match(self):
        self.candidates = []

    def contains(self, path):
        if self.anchor_path == path:
            return True
        for queue in self.candidates:
            if path in queue:
                return True
        return False
    
    def get_candidate_heads(self):
        return [(i, queue[-1]) for i, queue in enumerate(self.candidates)]
    
    def get_anchor_info(self):
        # (The original logic is unchanged; details are omitted for brevity.)
        if not self.anchor_path or not self.memory_manager:
            return None, 0
        anchor_basename = os.path.basename(self.anchor_path)
        for key, data in self.memory_manager.memory.items():
            period_list = data.get("period", [])
            if self.anchor_path in period_list:
                return key, len(period_list)
            if period_list and os.path.basename(period_list[-1]) == anchor_basename:
                return key, len(period_list)
        return None, 0

    # =========================================================
    # 🔥 Expiration check before appending.
    # =========================================================
    def append_to_candidate(self, idx, path):
        """
        [Candidate matched]
        Before appending, check the time span. An excessive gap indicates a stale candidate match;
        reject the match and remove that candidate.
        """
        if idx < 0 or idx >= len(self.candidates):
            return None

        current_frame = get_frame_idx(path)
        last_frame_path = self.candidates[idx][-1]
        last_frame = get_frame_idx(last_frame_path)

        # 1. Calculate the frame gap.
        gap = current_frame - last_frame

        # 2. Check for expiration (TTL check).
        # The gap > 1 guard tolerates anomalous gaps caused by parsing failures.
        # A gap greater than self.max_gap exceeds the allowed interruption.
        if 1 < gap > self.max_gap:
            # print(f"⚠️ [Expiration cleanup] Candidate queue {idx} (Last: {last_frame}) is too far from current frame {current_frame} (Gap: {gap}); removed.")
            
            # This stale queue matches visually but is inconsistent in time.
            # Remove the queue and return None to indicate a failed match.
            # The caller will then fall back to create_new_candidate.
            self.candidates.pop(idx)
            return None

        # 3. Append normally.
        self.candidates[idx].append(path)
        
        # 👑 Check whether this candidate can replace the anchor.
        if len(self.candidates[idx]) >= self.patience:
            winners = list(self.candidates[idx])
            self.anchor_path = winners[-1]
            self.candidates = [] 
            return winners 
        
        return None

    # =========================================================
    # 🔥 Batch cleanup when creating or maintaining candidates.
    # =========================================================
    def clean_stale_candidates(self, current_path):
        """
        Remove all candidate queues that have expired relative to the current frame.
        Call at the start of each frame or from create_new_candidate.
        """
        current_frame = get_frame_idx(current_path)
        if current_frame == -1: return

        # Keep queues where current frame - last frame <= max_gap.
        # Equivalently, remove queues whose gap exceeds max_gap.
        valid_candidates = []
        for queue in self.candidates:
            if not queue: continue
            last_frame = get_frame_idx(queue[-1])
            
            # Keep the queue if parsing failed or the gap is within the allowed range.
            if last_frame == -1 or (current_frame - last_frame <= self.max_gap):
                valid_candidates.append(queue)
            else:
                pass 
                print(f"🧹 [Cleanup] Removing expired candidate (Last: {last_frame}, Curr: {current_frame})")
        
        self.candidates = valid_candidates

    def create_new_candidate(self, path):
        """
        [Unmatched]: create a new candidate sequence.
        First remove stale candidates from memory.
        """
        # 1. Remove candidates that have expired at the current frame.
        self.clean_stale_candidates(path)

        # 2. Enforce the maximum queue count; if still full after cleanup, evict the oldest queue.
        if len(self.candidates) >= self.max_queues:
            self.candidates.pop(0) 
            
        self.candidates.append([path])

    def clear_all(self):
        self.candidates = []