"""Hand-level fingering optimization logic."""
from __future__ import annotations

import logging
from typing import Sequence

from pianoplayer.models import INote

logger = logging.getLogger(__name__)


class Hand:
    """Finger-assignment optimizer for one hand over a note sequence."""

    _SIZE_FACTORS = {
        "XXS": 0.33,
        "XS": 0.46,
        "S": 0.64,
        "M": 0.82,
        "L": 1.0,
        "XL": 1.1,
        "XXL": 1.2,
    }

    @classmethod
    def size_factor(cls, size: str) -> float:
        """Return the scaling factor for a named hand-size preset."""
        return cls._SIZE_FACTORS.get(size, cls._SIZE_FACTORS["M"])

    def __init__(self, noteseq: Sequence[INote], side: str = "right", size: str = "M") -> None:
        """Initialize hand geometry and optimization state."""
        self.LR = side

        # Finger rest positions (cm). Slot 0 is a dummy so finger ids map 1..5.
        # A slight asymmetry helps produce natural scale motion.
        self.frest: list[float | None]   = [None, -7.0, -2.8, 0.0, 2.8, 5.6]
        self.weights: list[float | None] = [None, 1.1, 1.0, 1.1, 0.9, 0.8]  # finger strength
        self.bfactor: list[float | None] = [None, 0.3, 1.0, 1.1, 0.8, 0.7]  # black key bias
        self.fingers = (1, 2, 3, 4, 5)
        self.noteseq = list(noteseq)
        self.fingerseq: list[list[float | None]] = []
        self.depth = 9
        self.autodepth = True
        self.verbose = True
        self.lyrics = False
        self.size = size

        # Hand-size scaling affects both geometry and physical constraints.
        self.hf = self.size_factor(size)
        for i in (1, 2, 3, 4, 5):
            if self.frest[i]:
                self.frest[i] *= self.hf
        logger.debug("Hand size preset %s (span %.2f cm).", size, 21 * self.hf)

        # Posture memory model: when disabled the hand always snaps to relaxed geometry.
        self.preserve_posture_memory = False
        self.relocation_alpha = 0.3
        self._has_position_state = False

        # Physical constraints applied when posture memory is enabled.
        self.max_span_cm = 21.0 * self.hf
        self.max_follow_lag_cm = 2.5 * self.hf
        self.min_finger_gap_cm = 0.15 * self.hf

        self.finger_positions = list(self.frest)
        self.cost = -1.0

    def set_fingers_positions(
        self,
        fings: Sequence[int],
        notes: Sequence[INote],
        i: int,
        *,
        finger_positions: list[float | None] | None = None,
        force_relaxed: bool = False,
    ) -> None:
        """Update finger positions after assigning note index ``i``.

        By default it updates ``self.finger_positions`` and tracks first-placement state.
        Pass ``finger_positions=...`` to update an external temporary state instead.
        """
        if finger_positions is None:
            finger_positions = self.finger_positions
            force_relaxed = not self._has_position_state

        fi = fings[i]
        note_x = notes[i].x
        targets = self._relaxed_targets(fi, note_x)
        if not targets:
            return

        # First global placement starts from relaxed hand geometry; then memory may apply.
        if force_relaxed or not self.preserve_posture_memory:
            for j in (1, 2, 3, 4, 5):
                finger_positions[j] = targets.get(j)
            finger_positions[fi] = note_x
            if finger_positions is self.finger_positions:
                self._has_position_state = True
            return

        for j in (1, 2, 3, 4, 5):
            target = targets.get(j)
            if target is None:
                finger_positions[j] = None
                continue
            if j == fi:
                # The active finger must exactly land on the current note.
                finger_positions[j] = note_x
                continue
            prev = finger_positions[j]
            if prev is None:
                finger_positions[j] = target
            else:
                # `relocation_alpha` is memory strength:
                # 0.0 -> fully relaxed target (default behavior),
                # 1.0 -> keep previous finger posture.
                finger_positions[j] = (
                    self.relocation_alpha * prev + (1.0 - self.relocation_alpha) * target
                )
        self._apply_position_constraints(finger_positions, fi, note_x, targets)
        if finger_positions is self.finger_positions:
            self._has_position_state = True

    def _relaxed_targets(self, fi: int, note_x: float) -> dict[int, float]:
        """Return relaxed absolute target positions for all fingers around pressed finger ``fi``."""
        ifx = self.frest[fi]
        if ifx is None:
            return {}
        targets: dict[int, float] = {}
        for j in (1, 2, 3, 4, 5):
            jfx = self.frest[j]
            if jfx is None:
                continue
            targets[j] = (jfx - ifx) + note_x
        return targets

    def _apply_position_constraints(
        self,
        finger_positions: list[float | None],
        fi: int,
        note_x: float,
        targets: dict[int, float],
    ) -> None:
        """Constrain posture memory so fingers follow the hand and keep realistic spread."""
        for j in (1, 2, 3, 4, 5):
            if j == fi:
                continue
            pos = finger_positions[j]
            target = targets.get(j)
            if pos is None or target is None:
                continue
            lag = pos - target
            if lag > self.max_follow_lag_cm:
                finger_positions[j] = target + self.max_follow_lag_cm
            elif lag < -self.max_follow_lag_cm:
                finger_positions[j] = target - self.max_follow_lag_cm

        # Preserve finger ordering to avoid impossible interpenetration/cross-over poses.
        for j in (2, 3, 4, 5):
            a = finger_positions[j - 1]
            b = finger_positions[j]
            if a is None or b is None:
                continue
            min_allowed = a + self.min_finger_gap_cm
            if b < min_allowed:
                finger_positions[j] = min_allowed

        # Hard cap on thumb-pinky spread around current contact note.
        if finger_positions[1] is not None and finger_positions[5] is not None:
            span = finger_positions[5] - finger_positions[1]
            if span > self.max_span_cm:
                limit = self.max_span_cm / 2.0
                for j in (1, 2, 3, 4, 5):
                    if j == fi or finger_positions[j] is None:
                        continue
                    off = finger_positions[j] - note_x
                    if off > limit:
                        finger_positions[j] = note_x + limit
                    elif off < -limit:
                        finger_positions[j] = note_x - limit

        # Keep active finger exactly on the note after clamping.
        finger_positions[fi] = note_x

    def ave_velocity(self, fingering: Sequence[int], notes: Sequence[INote]) -> float:
        """Compute average weighted finger velocity for a candidate fingering."""
        # Evaluate candidates from a stable starting posture without mutating shared state.
        finger_positions = list(self.finger_positions)
        self.set_fingers_positions(
            fingering,
            notes,
            0,
            finger_positions=finger_positions,
            force_relaxed=False,
        )

        vmean = 0.0
        for i in range(1, self.depth):
            na = notes[i - 1]
            nb = notes[i]
            fb = fingering[i]
            step = self._transition_cost(na, nb, fb, finger_positions)
            if step is None:
                continue
            vmean += step
            self.set_fingers_positions(
                fingering,
                notes,
                i,
                finger_positions=finger_positions,
                force_relaxed=False,
            )

        return vmean / (self.depth - 1)

    def _transition_cost(
        self,
        na: INote,
        nb: INote,
        fb: int,
        finger_positions: list[float | None],
    ) -> float | None:
        """Weighted motion cost for moving onto ``nb`` with finger ``fb``; ``None`` if undefined."""
        finger_pos = finger_positions[fb]
        if finger_pos is None:
            return None

        dx = abs(nb.x - finger_pos)
        dt = abs(nb.time - na.time) + 0.1
        v = dx / dt

        weight = self.weights[fb] or 1.0
        if nb.isBlack:
            bfactor = self.bfactor[fb] or 1.0
            v /= weight * bfactor
        else:
            v /= weight
        return v

    def skip(self, fa: int, fb: int, na: INote, nb: INote, hf: float, lr: str, level: int) -> bool:
        """Return True when a local finger transition is considered invalid/unlikely."""
        del level
        xba = nb.x - na.x

        if not na.isChord and not nb.isChord:
            # Same-finger repetitions on different notes are discouraged for short notes.
            if fa == fb and xba and na.duration < 4:
                return True
            if fa > 1:
                # Non-thumb crossing against melodic direction is disallowed.
                if fb > 1 and (fb - fa) * xba < 0:
                    return True
                # Thumb-under onto black key while moving up is disallowed.
                if fb == 1 and nb.isBlack and xba > 0:
                    return True
            # Fast thumb-out from black key to a lower note is disallowed.
            elif na.isBlack and xba < 0 and fb > 1 and na.duration < 2:
                return True

        elif na.isChord and nb.isChord and na.chordID == nb.chordID:
            axba = abs(xba) * hf / 0.8
            # Chord fingering order must respect hand directionality.
            if fa == fb:
                return True
            if fa < fb and lr == "left":
                return True
            if fa > fb and lr == "right":
                return True

            pair = (min(fa, fb), max(fa, fb))
            # Maximum allowed inter-finger stretch inside the same chord.
            threshold = {
                (3, 4): 5,
                (4, 5): 5,
                (2, 3): 6,
                (2, 4): 7,
                (3, 5): 8,
                (2, 5): 11,
                (1, 2): 12,
                (1, 3): 14,
                (1, 4): 16,
            }.get(pair)

            if threshold is not None and axba > threshold:
                return True

        return False

    def _resolve_window_depth(self, nseq: Sequence[INote]) -> int:
        """Look-ahead length for this window (3..9), capped by real notes still available."""
        wlen = len(nseq)
        if wlen <= 0:
            return 0
        if wlen == 1:
            return 1

        if self.autodepth:
            if nseq[0].isChord:
                depth = max(3, nseq[0].NinChord - nseq[0].chordnr + 1)
            else:
                tn0 = nseq[0].time
                depth = wlen
                for i in range(4, min(wlen, 9) + 1):
                    depth = i
                    if nseq[i - 1].time - tn0 > 3.5:
                        break
        else:
            depth = self.depth

        return max(2, min(depth, wlen, 9))

    def _edge_transition_cost(
        self,
        fa: int,
        fb: int,
        na: INote,
        nb: INote,
        fp_base: list[float | None],
    ) -> float | None:
        """Cost of assigning ``fb`` on ``nb`` after ``fa`` on ``na`` (one transition)."""
        if self.skip(fa, fb, na, nb, self.hf, self.LR, 0):
            return None
        fp_work = list(fp_base)
        self.set_fingers_positions([fa], [na], 0, finger_positions=fp_work, force_relaxed=False)
        return self._transition_cost(na, nb, fb, fp_work)

    def optimize_seq(self, nseq: Sequence[INote], istart: int) -> tuple[list[int], float]:
        """Search the best fingering for a look-ahead window under local constraints."""
        depth = self._resolve_window_depth(nseq)
        self.depth = depth
        if depth <= 0:
            return [0] * 9, 1.0e10

        if self.preserve_posture_memory:
            return self._optimize_seq_dfs(nseq, istart, depth)
        return self._optimize_seq_viterbi(nseq, istart, depth)

    def _optimize_seq_viterbi(
        self,
        nseq: Sequence[INote],
        istart: int,
        depth: int,
    ) -> tuple[list[int], float]:
        """Viterbi DP: O(depth * 25) when posture memory is off (Markov on finger)."""
        denom = max(1, depth - 1)
        u_start = list(self.fingers) if istart == 0 else [istart]
        base_fp = list(self.finger_positions)

        inf = 1.0e15
        prev: dict[int, float] = {f: 0.0 for f in u_start}
        back: list[dict[int, int]] = [{} for _ in range(depth)]
        for f in u_start:
            back[0][f] = 0

        for t in range(1, depth):
            curr: dict[int, float] = {}
            for fb in self.fingers:
                best_cost = inf
                best_fa = 0
                for fa, pc in prev.items():
                    step = self._edge_transition_cost(fa, fb, nseq[t - 1], nseq[t], base_fp)
                    if step is None:
                        continue
                    total = pc + step
                    if total < best_cost:
                        best_cost = total
                        best_fa = fa
                if best_cost < inf:
                    curr[fb] = best_cost
                    back[t][fb] = best_fa
            if not curr:
                return [0] * 9, 1.0e10
            prev = curr

        end_finger = min(prev, key=prev.get)
        minvel = prev[end_finger] / denom

        path = [0] * depth
        path[-1] = end_finger
        for t in range(depth - 1, 0, -1):
            path[t - 1] = back[t][path[t]]
        if depth > 1 and path[0] not in u_start:
            path[0] = u_start[0]

        best_fingering = path + [0] * (9 - depth)
        return best_fingering, minvel

    def _optimize_seq_dfs(
        self,
        nseq: Sequence[INote],
        istart: int,
        depth: int,
    ) -> tuple[list[int], float]:
        """Depth-first search (used when posture memory couples steps)."""
        denom = max(1, depth - 1)

        u_start = list(self.fingers) if istart == 0 else [istart]
        best_fingering = [0 for _ in range(9)]
        minvel = 1.0e10
        cost_bound = minvel * denom

        candidate = [0 for _ in range(9)]
        base_fp = list(self.finger_positions)
        fp_work = list(base_fp)

        def backtrack(level: int, partial_sum: float) -> None:
            nonlocal best_fingering, minvel, cost_bound
            if level == depth:
                velocity = partial_sum / denom
                if velocity < minvel:
                    best_fingering = list(candidate)
                    minvel = velocity
                    cost_bound = minvel * denom
                return

            if level == 0:
                for finger in u_start:
                    candidate[0] = finger
                    fp_work[:] = base_fp
                    self.set_fingers_positions(
                        candidate,
                        nseq,
                        0,
                        finger_positions=fp_work,
                        force_relaxed=False,
                    )
                    backtrack(1, partial_sum)
                return

            fp_snapshot = fp_work.copy()
            for finger in self.fingers:
                if self.skip(
                    candidate[level - 1],
                    finger,
                    nseq[level - 1],
                    nseq[level],
                    self.hf,
                    self.LR,
                    level + 1,
                ):
                    continue
                candidate[level] = finger
                fp_work[:] = fp_snapshot

                step = self._transition_cost(nseq[level - 1], nseq[level], finger, fp_work)
                if step is None:
                    backtrack(level + 1, partial_sum)
                    continue

                new_sum = partial_sum + step
                if new_sum >= cost_bound:
                    continue

                self.set_fingers_positions(
                    candidate,
                    nseq,
                    level,
                    finger_positions=fp_work,
                    force_relaxed=False,
                )
                backtrack(level + 1, new_sum)

        backtrack(0, 0.0)
        return best_fingering, minvel

    def _fill_lookahead_window(self, i: int) -> list[INote]:
        """Return up to nine real ``INote`` refs from ``i`` (no tail duplicate padding)."""
        seq = self.noteseq
        n = len(seq)
        if i >= n:
            return []
        return seq[i : min(i + 9, n)]

    def generate(
        self,
        start_measure: int = 0,
        nmeasures: int = 1000,
        show_progress=None,
    ) -> None:
        """Generate fingering assignments for the configured note sequence."""
        initial_autodepth = self.autodepth
        initial_depth = self.depth
        original_x = None

        if start_measure == 1:
            start_measure = 0

        if self.LR == "left":
            # Reuse right-hand geometry/cost logic by mirroring x-coordinates for LH.
            original_x = [anote.x for anote in self.noteseq]
            for anote in self.noteseq:
                anote.x = -anote.x

        self.fingerseq = []
        try:
            def preset_finger(value: int | str) -> int:
                """Normalize pre-annotated fingers to 1..5, or 0 when absent/invalid."""
                if isinstance(value, str):
                    text = value.strip()
                    if not text.lstrip("+-").isdigit():
                        return 0
                    value = int(text)
                finger = abs(int(value))
                return finger if 1 <= finger <= 5 else 0

            self.finger_positions = list(self.frest)
            self._has_position_state = False
            start_finger = 0
            out: list[int] = []
            vel = 0.0
            n_total = len(self.noteseq)
            max_measure = start_measure + nmeasures - 1
            self.depth = max(3, min(self.depth, 9))
            effective_total = 0
            for note in self.noteseq:
                if note.measure:
                    if note.measure < start_measure:
                        continue
                    if note.measure > max_measure:
                        break
                effective_total += 1
            processed_count = 0
            for i in range(n_total):
                an = self.noteseq[i]
                if an.measure:
                    if an.measure < start_measure:
                        continue
                    if an.measure > max_measure:
                        break
                processed_count += 1

                # Shorter real windows near the tail (no duplicate-note padding).
                ninenotes = self._fill_lookahead_window(i)
                if not ninenotes:
                    break

                anchored_finger = preset_finger(an.fingering)
                if anchored_finger:
                    # Preserve existing annotation and resume optimization from this anchor.
                    an.fingering = anchored_finger
                    out, vel = self.optimize_seq(ninenotes, anchored_finger)
                    start_finger = out[1] if len(out) > 1 else anchored_finger
                    self.set_fingers_positions(out, ninenotes, 0)
                    self.fingerseq.append(list(self.finger_positions))
                    an.cost = vel
                    if show_progress is not None:
                        show_progress(processed_count, effective_total, an.measure)
                    continue

                best_finger = 0
                if i > n_total - 10:
                    if len(out) > 1:
                        # Reuse remaining fingers from the previously solved 9-note window.
                        best_finger = out.pop(1)
                        # Keep solver state aligned with the actual finger applied to this note.
                        out[0] = best_finger
                        start_finger = out[1] if len(out) > 1 else best_finger
                    else:
                        out, vel = self.optimize_seq(ninenotes, start_finger)
                        best_finger = out[0]
                        start_finger = out[1] if len(out) > 1 else out[0]
                else:
                    out, vel = self.optimize_seq(ninenotes, start_finger)
                    best_finger = out[0]
                    start_finger = out[1] if len(out) > 1 else out[0]

                an.fingering = best_finger
                self.set_fingers_positions(out, ninenotes, 0)
                self.fingerseq.append(list(self.finger_positions))
                an.cost = vel

                if self.verbose:
                    hand_tag = "RH" if self.LR == "right" else "LH"
                    meas_tag = f"meas.{an.measure}" if an.measure else "meas.--"
                    seq_preview = str(out[0 : self.depth])
                    depth_tag = f" d={self.depth}" if self.autodepth else ""
                    if i < n_total - 10:
                        logger.info(
                            "%s %s f%s pitch=%s oct=%s v=%.1f %s%s",
                            hand_tag,
                            meas_tag,
                            best_finger,
                            an.pitch,
                            an.octave,
                            vel,
                            seq_preview,
                            depth_tag,
                        )
                    else:
                        logger.info(
                            "%s %s f%s pitch=%s oct=%s",
                            hand_tag,
                            meas_tag,
                            best_finger,
                            an.pitch,
                            an.octave,
                        )
                elif show_progress is None and i and not i % 100 and an.measure:
                    logger.info(
                        "%s progress %s/%s notes (measure %s)",
                        "RH" if self.LR == "right" else "LH",
                        i,
                        n_total,
                        an.measure + 1,
                    )

                if show_progress is not None:
                    show_progress(processed_count, effective_total, an.measure)
        finally:
            self.autodepth = initial_autodepth
            self.depth = initial_depth
            if original_x is not None:
                # Restore original LH coordinates for downstream consumers.
                for anote, x in zip(self.noteseq, original_x):
                    anote.x = x
