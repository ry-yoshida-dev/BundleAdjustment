from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, IntegerArray

from .bundle_state import BundleState
from .linearization import Linearization
from .normal_equations import NormalEquations
from .observation_evaluation import ObservationEvaluation
from .problem_context import ProblemContext
from .problem_structure import ProblemStructure


@dataclass(frozen=True)
class ActiveProblem:
    """
    The active observations at one state, with their structure and normal equations.

    One mask of active observations defines the cost, the linear model, and the
    structure alike, so the gain ratio compares like with like. Observations
    whose derivatives are invalid are deactivated before the normal equations are
    built.

    Parameters
    ----------
    is_active : BoolArray
        Whether each observation is used, with shape (O,).
    structure : ProblemStructure
        Sparsity of the active observations.
    evaluation : ObservationEvaluation
        Evaluation of the structure rows at the state.
    equations : NormalEquations
        Normal equations at the state.
    """

    is_active: BoolArray
    structure: ProblemStructure
    evaluation: ObservationEvaluation
    equations: NormalEquations

    @classmethod
    def create(
        cls,
        context: ProblemContext,
        state: BundleState,
        is_active: BoolArray,
        evaluation: ObservationEvaluation,
        evaluation_rows: IntegerArray,
        structure: ProblemStructure | None = None,
    ) -> ActiveProblem:
        """
        Linearize the active observations at ``state``.

        Parameters
        ----------
        context : ProblemContext
            Observations, blocks, and settings.
        state : BundleState
            Parameters to linearize at.
        is_active : BoolArray
            Whether each observation is used, with shape (O,).
        evaluation : ObservationEvaluation
            Evaluation at ``state`` of at least the active observations.
        evaluation_rows : IntegerArray
            Observation of each row of ``evaluation``.
        structure : ProblemStructure or None, default None
            Structure of exactly the active observations, to reuse; ``None``
            builds it.
        """
        positions = np.zeros(context.observations.count, dtype=np.int64)
        positions[evaluation_rows] = np.arange(len(evaluation_rows))
        active = np.array(is_active)
        while True:
            if structure is None:
                structure = ProblemStructure.create(
                    context.observations,
                    active,
                    context.layout,
                    state.intrinsic_indices,
                    context.chunk_entries,
                    context.is_reduced_system_formed,
                )
            rows_evaluation = evaluation.take(positions[structure.rows])
            linearization = Linearization.compute(
                state,
                rows_evaluation,
                structure,
                context.layout,
                context.whitening,
                context.loss,
                context.derivative_method,
                context.relative_step,
            )
            if np.all(linearization.is_valid):
                break
            active[structure.rows[~linearization.is_valid]] = False
            structure = None
        return cls(
            is_active=active,
            structure=structure,
            evaluation=rows_evaluation,
            equations=NormalEquations.build(linearization, structure, context.layout),
        )

    @property
    def cost(self) -> float:
        """Return the robust cost ``0.5 · Σ ρ(s)`` of the active observations."""
        return self.evaluation.cost()

    def advanced(
        self,
        context: ProblemContext,
        state: BundleState,
        evaluation: ObservationEvaluation,
    ) -> ActiveProblem:
        """
        Return the problem at an accepted state, deactivating newly invalid observations.

        Parameters
        ----------
        context : ProblemContext
            Observations, blocks, and settings.
        state : BundleState
            Accepted parameters.
        evaluation : ObservationEvaluation
            Evaluation of this problem's structure rows at ``state``.
        """
        rows = self.structure.rows
        if np.all(evaluation.is_valid):
            return ActiveProblem.create(
                context, state, self.is_active, evaluation, rows, self.structure
            )
        is_active = np.array(self.is_active)
        is_active[rows[~evaluation.is_valid]] = False
        return ActiveProblem.create(context, state, is_active, evaluation, rows)
