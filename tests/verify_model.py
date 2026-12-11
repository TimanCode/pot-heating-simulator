import argparse
import json
import sys
from pathlib import Path
import numpy as np
from scipy.sparse.linalg import splu, LinearOperator, onenormest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from physics.model import Experiment
from physics.boundaries import HeatExchange
from numerics.mesh import generate
from numerics.assembly import assemble, BARY, QUAD
from numerics.linear import LinearStep
from numerics.loads import volume_load, boundary_load
from numerics.solver import HeatSolver


def error_norm(mesh, values, exact):
    xyz = np.einsum('qi,eid->eqd', BARY, mesh.points[mesh.triangles])
    approx = np.einsum('qi,ei->eq', BARY, values[mesh.triangles])
    weight = 2*np.pi*mesh.areas[:, None]*QUAD*xyz[:, :, 0]
    error = approx-exact(xyz[:, :, 0], xyz[:, :, 1])
    return float(np.sqrt(np.sum(weight*error**2)/weight.sum()))


def stationary(mat, load, fixed, values, operator=None):
    operator = mat.operator if operator is None else operator
    free = np.setdiff1d(np.arange(len(load)), fixed)
    u = np.empty(len(load))
    u[fixed] = values
    rhs = load[free]-operator[free][:, fixed]@u[fixed]
    u[free] = splu(operator[free][:, free].tocsc()).solve(rhs)
    residual = operator@u-load
    relative = np.max(abs(residual[free]))/max(1., np.max(abs(rhs)))
    return u, float(relative)


def smooth(model, r, z, t=0.):
    a, b = np.pi/model.radius, np.pi/model.height
    decay = np.exp(-t/40)
    c = 5*decay
    u = 40+c*np.cos(a*r)*np.cos(b*z)
    ur = -c*a*np.sin(a*r)*np.cos(b*z)
    uz = -c*b*np.cos(a*r)*np.sin(b*z)
    lap = -c*((a*a+b*b)*np.cos(a*r)+a*a*np.sinc(a*r/np.pi))*np.cos(b*z)
    return u, ur, uz, lap


def source(model, flow, r, z, t=0., transient=False):
    u, ur, uz, lap = smooth(model, r, z, t)
    velocity = flow.velocity(r, z)
    ut = -(u-40)/40 if transient else 0.
    return model.water.volumetric_capacity*(ut+velocity[..., 0]*ur+velocity[..., 1]*uz)-model.water.conductivity*lap


def matrix_tests():
    m = Experiment()
    mesh = generate(m)
    a = assemble(m, mesh)
    one = np.ones(len(mesh.points))
    volume = np.pi*m.radius**2*m.height
    constant = LinearStep(a.mass, a.operator).solve(20*one, .3, a.rhs-a.flux_rhs)
    checks = dict(volume_relative_error=abs(a.capacity_weights.sum()/m.water.volumetric_capacity/volume-1),
                  mass_symmetry=float(abs(a.mass_consistent-a.mass_consistent.T).max()),
                  conductivity_symmetry=float(abs(a.conductivity-a.conductivity.T).max()),
                  conductivity_constant=float(max(abs(a.conductivity@one))),
                  convection_constant=float(max(abs(a.convection@one))),
                  convection_energy=float(max(abs(a.convection.T@one))),
                  constant_error=float(max(abs(constant-20))),
                  input_power_error=float(abs(a.flux_rhs.sum()-m.input_power)),
                  volume_load_error=float(max(abs(volume_load(mesh, lambda r,z: m.water.volumetric_capacity)-a.capacity_weights))))
    assert checks['volume_relative_error'] < 1e-12
    assert checks['constant_error'] < 1e-10
    assert checks['input_power_error'] < 1e-10
    assert checks['volume_load_error'] < 1e-10
    assert max(checks[k] for k in ('mass_symmetry','conductivity_symmetry','conductivity_constant','convection_constant','convection_energy')) < 1e-10
    r,z = mesh.points.T
    h=1e-6
    rr,zz=np.meshgrid(np.linspace(.001,.099,101),np.linspace(.001,.079,101))
    v=a.flow.velocity
    div=((rr+h)*v(rr+h,zz)[...,0]-(rr-h)*v(rr-h,zz)[...,0])/(2*h*rr)+(v(rr,zz+h)[...,1]-v(rr,zz-h)[...,1])/(2*h)
    checks['divergence_max']=float(abs(div).max())
    checks['normal_velocity_max']=max(float(abs(v(0,z)[...,0]).max()),float(abs(v(m.radius,z)[...,0]).max()),float(abs(v(r,0)[...,1]).max()),float(abs(v(r,m.height)[...,1]).max()))
    assert checks['divergence_max'] < 1e-7 and checks['normal_velocity_max'] < 1e-12
    return checks


def patch_tests():
    m=Experiment(bottom_mode='temperature',bottom=80,convection=False,
                 exchange=HeatExchange(True,20,0,12))
    mesh=generate(m); a=assemble(m,mesh)
    fixed=np.arange(m.nr+1)
    slope=12*(20-80)/(m.water.conductivity+12*m.height)
    u,res=stationary(a,a.rhs,fixed,m.bottom)
    exact=lambda r,z: 80+slope*z
    result=dict(robin_linear_max_error=float(max(abs(u-exact(*mesh.points.T)))),robin_residual=res)
    assert result['robin_linear_max_error'] < 1e-8
    m.exchange=HeatExchange(False)
    a=assemble(m,mesh)
    load=boundary_load(mesh,'top',lambda r,z: m.water.conductivity*40/m.height)
    u,res=stationary(a,load,fixed,20.)
    result['flux_linear_max_error']=float(max(abs(u-(20+40*mesh.points[:,1]/m.height))))
    assert result['flux_linear_max_error'] < 1e-8
    return result


def spatial_tests():
    rows=[]
    for convection in (False,True):
        for nr,nz in ((20,24),(40,48),(80,96)):
            m=Experiment(nr=nr,nz=nz,bottom_mode='temperature',convection=convection,exchange=HeatExchange(False))
            mesh=generate(m); a=assemble(m,mesh)
            fixed=np.arange(nr+1)
            exact=lambda r,z: smooth(m,r,z)[0]
            load=volume_load(mesh,lambda r,z: source(m,a.flow,r,z))
            for scheme,operator in (('monotone',a.operator),('galerkin',a.conductivity+a.convection)):
                u,res=stationary(a,load,fixed,exact(*mesh.points[fixed].T),operator)
                row=dict(convection=convection,nr=nr,nz=nz,scheme=scheme,l2=error_norm(mesh,u,exact),
                         nodal_max=float(max(abs(u-exact(*mesh.points.T)))),residual=res)
                rows.append(row)
                print('spatial',row,flush=True)
    for convection in (False,True):
        for scheme in ('monotone','galerkin'):
            group=[x for x in rows if x['convection']==convection and x['scheme']==scheme]
            assert group[-1]['l2'] < group[0]['l2']
            for prev,row in zip(group,group[1:]): row['order']=float(np.log2(prev['l2']/row['l2']))
    return rows


def temporal_tests():
    m=Experiment(convection=True,power=0,exchange=HeatExchange(False))
    mesh=generate(m); a=assemble(m,mesh)
    rows=[]
    for dt in (1.,.5,.25,.125):
        u=np.full(len(mesh.points),20.)
        step=LinearStep(a.mass,a.operator)
        for k in range(round(10/dt)):
            t=(k+1)*dt
            load=volume_load(mesh,lambda r,z: 2*.1*t*m.water.volumetric_capacity)
            u=step.solve(u,dt,load)
        error=float(max(abs(u-30)))
        assert abs(error-dt) < 1e-8
        rows.append(dict(dt=dt,error=error,theoretical_error=dt))
    return rows


def coupled_tests():
    rows=[]
    for nr,nz in ((20,24),(40,48),(80,96)):
        m=Experiment(nr=nr,nz=nz,bottom_mode='temperature',exchange=HeatExchange(False))
        mesh=generate(m); a=assemble(m,mesh); fixed=np.arange(nr+1)
        r,z=mesh.points.T
        u=smooth(m,r,z)[0]
        step=LinearStep(a.mass,a.operator,fixed)
        dt=.1
        for k in range(200):
            t=(k+1)*dt
            load=volume_load(mesh,lambda r,z: source(m,a.flow,r,z,t,True))
            u=step.solve(u,dt,load,smooth(m,*mesh.points[fixed].T,t)[0])
        rows.append(dict(nr=nr,nz=nz,dt=dt,time=20.,l2=error_norm(mesh,u,lambda r,z: smooth(m,r,z,20)[0]),
                         minimum=float(u.min()),maximum=float(u.max())))
        print('coupled',rows[-1],flush=True)
    assert rows[-1]['l2'] < rows[0]['l2']
    return rows


def radial_tests():
    rows=[]
    for nr,nz in ((20,24),(40,48),(80,96)):
        m=Experiment(nr=nr,nz=nz,bottom_mode='temperature',convection=False,
                     exchange=HeatExchange(True,0,6,12))
        mesh=generate(m); a=assemble(m,mesh); fixed=np.arange(nr+1)
        exact=lambda r,z: 20+10*(r/m.radius)**2+15*(z/m.height)**2
        f=-m.water.conductivity*(40/m.radius**2+30/m.height**2)
        load=volume_load(mesh,lambda r,z: f)
        load+=boundary_load(mesh,'wall',lambda r,z: 6*exact(r,z)+m.water.conductivity*20/m.radius)
        load+=boundary_load(mesh,'top',lambda r,z: 12*exact(r,z)+m.water.conductivity*30/m.height)
        u,res=stationary(a,load,fixed,exact(*mesh.points[fixed].T))
        rows.append(dict(nr=nr,nz=nz,l2=error_norm(mesh,u,exact),residual=res))
    assert rows[-1]['l2'] < rows[0]['l2']/3
    return rows


def conditioning_tests():
    np.random.seed(123)
    rows=[]
    for conductivity,capacity,dt in ((.6,4180,.1),(.6,4180,100.),(.000006,4180,100.),(.6,1.,100.),(.6,41800000.,.1)):
        m=Experiment()
        m.water.conductivity=conductivity; m.water.capacity=capacity
        mesh=generate(m); a=assemble(m,mesh)
        b=(a.mass/dt+a.operator).tocsc(); factor=splu(b)
        inverse=LinearOperator(b.shape,matvec=factor.solve,rmatvec=lambda x: factor.solve(x,trans='T'))
        norm=float(abs(b).sum(axis=0).max())
        condition=norm*float(onenormest(inverse))
        rhs=a.mass@np.full(len(mesh.points),20.)/dt+a.rhs
        u=factor.solve(rhs)
        norm_inf=float(abs(b).sum(axis=1).max())
        residual=float(max(abs(b@u-rhs))/(norm_inf*max(abs(u))+max(abs(rhs))))
        assert residual < 1e-12
        rows.append(dict(conductivity=conductivity,capacity=capacity,dt=dt,condition_1_estimate=condition,backward_error=residual,max_peclet=a.diagnostics['max_peclet']))
    return rows


def physical_tests():
    rows=[]
    cases=[('bottom100_insulated',dict(bottom_mode='temperature',bottom=100,exchange=HeatExchange(False))),
           ('bottom100_losses',dict(bottom_mode='temperature',bottom=100)),
           ('bottom120_losses',dict(bottom_mode='temperature',bottom=120)),
           ('power1000_losses',dict(power=1000)),('power2000_losses',dict(power=2000)),
           ('power2000_insulated',dict(power=2000,exchange=HeatExchange(False)))]
    for name,kwargs in cases:
        m=Experiment(tolerance=.1,automatic_step=False,step=2.,**kwargs)
        s=HeatSolver(m)
        average_error=0.
        while s.reason=='running':
            s.advance()
            if name=='power2000_insulated':
                mean=float(s.matrices.capacity_weights@s.temperature/s.matrices.capacity_weights.sum())
                exact=m.initial+m.input_power*s.time/s.matrices.capacity_weights.sum()
                average_error=max(average_error,abs(mean-exact))
        stats=s.snapshot()['stats']
        row=dict(name=name,reason=s.reason,time=s.time,minimum=stats['minimum'],mean=stats['mean'],maximum=stats['maximum'],
                 energy_error=stats['energy_error'],analytic_mean_error=average_error)
        assert abs(row['energy_error']) < 1e-3
        if name=='power2000_insulated': assert average_error < 1e-7
        rows.append(row)
        print('physical',row,flush=True)
    return rows


def regression_tests():
    s=HeatSolver(Experiment())
    while s.reason=='running': s.advance()
    stats=s.snapshot()['stats']
    assert abs(s.time-890.5) < 1e-6
    assert stats['minimum'] >= 100 and stats['maximum'] > 100
    assert abs(stats['energy_error']) < 1e-3
    hot=HeatSolver(Experiment(initial=120,bottom=150,bottom_mode='temperature',target=130,
                              automatic_step=False,step=1,time_limit=2))
    assert hot.temperature.min() == 120
    hot.advance()
    assert hot.temperature.max() >= 150-1e-9
    assert hot.temperature.min() >= 20-1e-9
    return dict(default_time=s.time,default_energy_error=stats['energy_error'],default_maximum=stats['maximum'],
                hot_initial_minimum=float(hot.temperature.min()),hot_bottom_maximum=float(hot.temperature.max()))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parents[1]/'logs'/'verification.json')
    parser.add_argument('--physical',action='store_true')
    args=parser.parse_args()
    results=dict(matrix=matrix_tests(),patch=patch_tests(),radial=radial_tests(),spatial=spatial_tests(),temporal=temporal_tests(),
                 coupled=coupled_tests(),conditioning=conditioning_tests(),regression=regression_tests())
    if args.physical: results['physical']=physical_tests()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(results,ensure_ascii=False,indent=2))
    print('все проверки пройдены')


if __name__=='__main__': main()
