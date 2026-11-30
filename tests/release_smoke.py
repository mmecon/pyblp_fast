"""Small installed-package checks; no pytest dependency."""
import json
from pathlib import Path
import numpy as np
import pyblp
pyblp.options.digits = 3

pyblp.options.verbose=False

def main():
    data=pyblp.build_id_data(T=20,J=8,F=3)
    formulations=(pyblp.Formulation('1 + prices + x'),pyblp.Formulation('0 + x + prices'),pyblp.Formulation('1 + x + w'))
    integration=pyblp.Integration('product',4)
    sim=pyblp.Simulation(formulations,data,beta=[1,-3,1],sigma=[[.5,0],[0,.3]],gamma=[1,.5,.5],
                         integration=integration,seed=0,xi_variance=.2,omega_variance=.2,correlation=.7,costs_type='log')
    simulated=sim.replace_endogenous()
    problem=simulated.to_problem()
    kwargs=dict(sigma=[[.4,0],[0,.2]],beta=[None,-2,None],method='1s',optimization=pyblp.Optimization('return'),
                check_optimality='gradient')
    fit=problem.solve(**kwargs)
    numeric=problem.solve(**kwargs,finite_differences=True)
    assert np.isfinite(fit.objective).all()
    assert np.isfinite(fit.gradient).all()
    gradient_error=float(np.max(np.abs(fit.gradient-numeric.gradient)/np.maximum(1,np.abs(numeric.gradient))))
    assert gradient_error<2e-5,gradient_error
    prices=fit.compute_prices()
    price_error=float(np.max(np.abs(prices-simulated.product_data.prices)))
    assert price_error<1e-8,price_error
    csvs=list((Path(pyblp.__file__).parent/'data').glob('*.csv'))
    assert len(csvs)>=8,'Bundled upstream example CSV data missing'
    print(json.dumps(dict(status='passed',version=pyblp.__version__,module=str(Path(pyblp.__file__).resolve()),
                         scaled_gradient_error=gradient_error,price_error=price_error,example_csvs=len(csvs)),indent=2))

if __name__=='__main__': main()
