import numpy as np
from scipy.optimize import minimize_scalar


class Circulation:
    def __init__(self, model):
        self.radius, self.height = model.radius, model.height
        self.maximum = model.max_speed if model.convection else 0.

        def peak_squared(x):
            x = np.asarray(x)
            b = np.pi*self.radius/self.height*x*(1-x*x)**2
            c = 2*(1-x*x)*(1-3*x*x)
            denominator = 4*b*b-c*c
            q = np.where(denominator > 1e-30, np.minimum(1., 2*b*b/np.maximum(denominator, 1e-30)), 1.)
            return 4*b*b*q*(1-q)+c*c*q*q
        x = np.linspace(0, 1, 2049)
        y = peak_squared(x)
        i = int(y.argmax())
        refined = minimize_scalar(lambda a: -float(peak_squared(a)), bounds=(x[max(i-2, 0)], x[min(i+2, 2048)]), method="bounded")
        peak = np.sqrt(max(float(y.max()), -refined.fun))

        self.amplitude = -self.maximum/peak


    def velocity(self, r, z):
        r, z = np.broadcast_arrays(np.asarray(r), np.asarray(z))
        x = r/self.radius
        vr = -self.amplitude*r*(1-x*x)**2*np.pi/self.height*np.sin(2*np.pi*z/self.height)
        vz = 2*self.amplitude*(1-x*x)*(1-3*x*x)*np.sin(np.pi*z/self.height)**2
        return np.stack((vr, vz), axis=-1)
