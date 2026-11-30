"""Evaluate small simulated problems that exercise each fast path and fallback, to compare fast and stock pyBLP.

Usage: python equivalence.py output.npz [pseudo]

The package is taken from PYBLP_PATH (by default the fast copy in this folder's parent). Classic inverses are used
unless "pseudo" is passed, so that stock and fast pyBLP invert the same matrices in the same way. Compare two outputs
with python equivalence.py --compare stock.npz fast.npz.
"""

import os
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.environ.get('PYBLP_PATH', str(pathlib.Path(__file__).resolve().parents[1])))
import pyblp  # noqa: E402
pyblp.options.digits = 3


class OnesWeights:
    """Weights of one over agents and first choices including the outside option."""

    def __call__(self, t, p, a):
        return np.ones((a.size, 1 + p.size))


class SecondChoiceWeights:
    """Weights of one over agents, inside first choices, and second choices including the outside option."""

    def __call__(self, t, p, a):
        return np.ones((a.size, p.size, 1 + p.size))


class DemographicTimesX:
    """Values d_i * x_j, with x = 0 for the outside option."""

    def __call__(self, t, p, a):
        return np.outer(a.demographics[:, 0], np.r_[0, p.x.flat])


class InsideIndicator:
    """Values 1{j > 0}."""

    def __call__(self, t, p, a):
        return np.outer(np.ones(a.size), np.r_[0, np.ones(p.size)])


class SecondChoiceX:
    """Values x_j * x_k for first choice j and second choice k, with x = 0 for the outside option."""

    def __call__(self, t, p, a):
        x = p.x.flatten()
        return np.broadcast_to(x[None, :, None] * np.r_[0, x][None, None], (a.size, p.size, 1 + p.size)).copy()


class Ratio:
    """A ratio of two micro parts."""

    def __call__(self, v):
        return v[0] / v[1]


class RatioGradient:
    """The gradient of a ratio of two micro parts."""

    def __call__(self, v):
        return [1 / v[1], -v[0] / v[1]**2]


def simulate(case):
    """Simulate data and build a problem for a case."""
    nested = case.get('nested', False)
    J = case.get('J', 15)
    F = case.get('F', 4)
    T = 8
    I = 60
    id_data = pyblp.build_id_data(T=T, J=J, F=F)
    product_data = {'market_ids': id_data.market_ids, 'firm_ids': id_data.firm_ids}
    if nested:
        product_data['nesting_ids'] = np.arange(id_data.market_ids.size) % 2
    rng = np.random.default_rng(0)
    agent_data = pd.DataFrame({
        'market_ids': np.repeat(np.unique(id_data.market_ids), I),
        'weights': 1 / I,
        'nodes0': rng.normal(size=T * I),
        'nodes1': rng.normal(size=T * I),
        'd': rng.uniform(0.5, 1.5, size=T * I),
    })
    formulations = (
        pyblp.Formulation('1 + prices + x'),
        pyblp.Formulation('0 + x + prices'),
        pyblp.Formulation('1 + x + z'),
    )
    agent_formulation = pyblp.Formulation('0 + d')
    sigma = np.diag([0.8, 0.3])
    pi = np.array([[0.4], [0.2]])
    simulation = pyblp.Simulation(
        formulations, product_data, beta=[1, -3, 1], sigma=sigma, pi=pi, gamma=[1, 1, 0.5],
        rho=0.3 if nested else None, agent_formulation=agent_formulation, agent_data=agent_data, xi_variance=0.3,
        omega_variance=0.3, correlation=0.5, costs_type='linear', epsilon_scale=case.get('epsilon_scale', 1),
        rc_types=case.get('rc_types'), seed=0,
    )
    results = simulation.replace_endogenous()
    data = pd.DataFrame(pyblp.data_to_dict(results.product_data))

    # over-identify both sides with sums of characteristics of the same firm's other products and of rivals' products,
    #   so that supply moments, which are otherwise zero by construction, depend on markups
    data = data.drop(columns=[c for c in data.columns if c.startswith(('demand_instruments', 'supply_instruments'))])
    blp_instruments = pyblp.build_blp_instruments(pyblp.Formulation('0 + x + z'), data)
    blp_instruments = blp_instruments[:, blp_instruments.std(axis=0) > 1e-8]
    for k, column in enumerate(np.c_[data['z'], blp_instruments].T):
        data[f'demand_instruments{k}'] = column
    for k, column in enumerate(blp_instruments.T):
        data[f'supply_instruments{k}'] = column

    if case.get('ownership') == 'partial':
        ownership = pyblp.build_ownership(data, lambda f, g: 1 if f == g else 0.3)
        data = data.drop(columns=[c for c in data.columns if c.startswith('ownership')])
        for k in range(ownership.shape[1]):
            data[f'ownership{k}'] = ownership[:, k]
    problem = pyblp.Problem(
        formulations, data, agent_formulation, agent_data, costs_type='linear',
        epsilon_scale=case.get('epsilon_scale', 1), rc_types=case.get('rc_types'),
    )

    micro_moments = []
    if case.get('micro', True):
        dataset = pyblp.MicroDataset('first', observations=1000, compute_weights=OnesWeights())
        numerator = pyblp.MicroPart('d x', dataset, compute_values=DemographicTimesX())
        denominator = pyblp.MicroPart('inside', dataset, compute_values=InsideIndicator())
        micro_moments.append(pyblp.MicroMoment(
            'E[d x | inside]', 0.5, [numerator, denominator], compute_value=Ratio(), compute_gradient=RatioGradient(),
        ))
        micro_moments.append(pyblp.MicroMoment('E[inside]', 0.4, denominator))
    if case.get('second_choices'):
        dataset = pyblp.MicroDataset('second', observations=500, compute_weights=SecondChoiceWeights())
        micro_moments.append(pyblp.MicroMoment(
            'E[x_j x_k]', 0.2, pyblp.MicroPart('x x', dataset, compute_values=SecondChoiceX()),
        ))
    return problem, sigma, pi, (0.3 if nested else None), micro_moments


CASES = {
    'BLP, supply, micro': {},
    'BLP, supply, micro, second choices': {'second_choices': True},
    'BLP, supply, micro, chunks': {'chunks': 3},
    'BLP, supply, micro, single-product firms': {'F': 15},
    'BLP, supply, micro, partial ownership': {'ownership': 'partial'},
    'BLP, supply, micro, log coefficient': {'rc_types': ['log', 'linear']},
    'BLP, supply, micro, epsilon scale': {'epsilon_scale': 0.7},
    'nested BLP, supply, micro': {'nested': True},
    'BLP, supply, micro, 2 processes': {'processes': 2},
}


def evaluate(output, pseudo):
    """Evaluate each case at the true and at perturbed parameters and save the results."""
    pyblp.options.verbose = False
    pyblp.options.pseudo_inverses = pseudo
    saved = {}
    for name, case in CASES.items():
        problem, sigma, pi, rho, micro_moments = simulate(case)
        pyblp.options.micro_computation_chunks = case.get('chunks', 1)
        for label, scale in [('true', 1.0), ('perturbed', 1.3)]:
            processes = case.get('processes', 1)
            with pyblp.parallel(processes) if processes > 1 else open(os.devnull):
                results = problem.solve(
                    sigma=sigma * scale, pi=pi * scale, rho=None if rho is None else rho * scale, beta=[np.nan, -3 * scale, np.nan],
                    optimization=pyblp.Optimization('return'), iteration=pyblp.Iteration('squarem', {'atol': 1e-14}),
                    micro_moments=micro_moments, method='1s', check_optimality='gradient',
                )
                key = f'{name} | {label}'
                saved[f'{key} | objective'] = results.objective
                saved[f'{key} | gradient'] = results.gradient
                saved[f'{key} | delta'] = results.delta
                saved[f'{key} | covariances'] = results.parameter_covariances
                saved[f'{key} | micro'] = results.micro
                saved[f'{key} | elasticities'] = results.compute_elasticities()
                saved[f'{key} | surpluses'] = results.compute_consumer_surpluses()
                saved[f'{key} | diversions'] = results.compute_diversion_ratios()
                saved[f'{key} | prices'] = results.compute_prices(iteration=pyblp.Iteration('simple', {'atol': 1e-14}))
        print(f'{name}: objective {saved[f"{name} | perturbed | objective"].item():.10e}', flush=True)
    pyblp.options.micro_computation_chunks = 1
    np.savez(output, **saved)


def compare(reference_path, other_path):
    """Print the largest relative difference of each kind of output across cases."""
    reference = np.load(reference_path)
    other = np.load(other_path)
    worst = {}
    for key in reference.files:
        x, y = reference[key], other[key]
        scale = max(np.nanmax(np.abs(x)), 1e-300) if x.size else 1
        difference = np.nanmax(np.abs(x - y)) / scale if x.size else 0
        if not np.array_equal(np.isnan(x), np.isnan(y)):
            difference = np.inf
        name, label, kind = key.split(' | ')
        print(f'{name:45} {label:9} {kind:12} {difference:.2e}')
        worst[kind] = max(worst.get(kind, 0), difference)
    print('largest relative differences:', {k: f'{v:.1e}' for k, v in worst.items()})


if __name__ == '__main__':
    if sys.argv[1] == '--compare':
        compare(sys.argv[2], sys.argv[3])
    else:
        print(f'pyblp from {pyblp.__file__}', flush=True)
        evaluate(sys.argv[1], len(sys.argv) > 2 and sys.argv[2] == 'pseudo')
