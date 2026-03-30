# local_window_refinement.py

import numpy as np


class LocalWindowRefiner:
    """
    Local window pairwise refinement for frame ordering.
    This module takes an initial ordered list of frames and
    improves local ordering using pairwise comparisons.
    """

    def __init__(self, window_size=5):
        self.window_size = window_size

    def pairwise_compare(self, emb_a, emb_b):
        """
        Simple comparison between two embeddings.
        Returns True if A should come before B.
        """

        score_a = np.linalg.norm(emb_a)
        score_b = np.linalg.norm(emb_b)

        return score_a < score_b

    def refine_window(self, frame_ids, embeddings):
        """
        Perform pairwise voting inside a window.
        """

        print(f"\nRefining window: {frame_ids}")

        wins = {fid: 0 for fid in frame_ids}

        for i in range(len(frame_ids)):
            for j in range(i + 1, len(frame_ids)):

                fid_i = frame_ids[i]
                fid_j = frame_ids[j]

                emb_i = embeddings[i]
                emb_j = embeddings[j]

                if self.pairwise_compare(emb_i, emb_j):
                    wins[fid_i] += 1
                    print(f"Pairwise decision: {fid_i} before {fid_j}")
                else:
                    wins[fid_j] += 1
                    print(f"Pairwise decision: {fid_j} before {fid_i}")

        sorted_window = sorted(frame_ids, key=lambda x: wins[x], reverse=True)

        print("Refined window order:", sorted_window)

        return sorted_window

    def refine_sequence(self, frame_ids, embeddings):
        """
        Slide a window over the sequence and refine locally.
        """

        print("\nStarting local window refinement...")
        print("Window size:", self.window_size)

        refined = frame_ids.copy()

        for start in range(len(frame_ids) - self.window_size + 1):

            window_ids = refined[start:start + self.window_size]
            window_embs = embeddings[start:start + self.window_size]

            refined_window = self.refine_window(window_ids, window_embs)

            refined[start:start + self.window_size] = refined_window

        print("\nFinal refined sequence:")
        print(refined)

        return refined