import sys
import subprocess
import os
packages = ["numpy", "matplotlib", "scipy"]

for package in packages:
    try:
        __import__(package)
    except ImportError:
        print(f"Installing {package}...")
        subprocess.check_call([sys.executable, "-m", "conda", "install", package])

# standard library imports
from multiprocessing import Pool, cpu_count
from dataclasses import dataclass
import itertools
from typing import Tuple, List, Optional

# third-party imports
import numpy as np
import mpmath
import pandas as pd
import scipy as scp
import matplotlib.pyplot as plt
from scipy.optimize import root
from scipy.interpolate import interp1d
from scipy.fft import fft, ifft
from scipy.stats import vonmises
from scipy import stats
from scipy.ndimage import zoom
import matplotlib.colors as colors
from tqdm.notebook import tqdm

# dataclass & main model class
@dataclass
class ModelParams:
    #plasticity/forgetting params
    beta: float
    q0: float
    alpha: float

    #time constants
    tau_q: float
    tau_r: float

    #weight footprint scale constants specifically to modify subject 4 in figure 10, should always be one otherwise
    w_x_scale: float

class MetaStableNeuronModel:
    def __init__(self, params: ModelParams, n_points: int = 2**13, precompute: bool = True, u_til=None, a_vec=None, qprof=None, rprof=None):
        #Setting up the model
        #Again the w_x_scale parameter should always be 1. We found scaling in this manner was fine for a small range of parameters, there is no guarantee of stable bumps
        self.p = params
        self.n = n_points + 1
        self.x = np.linspace(-np.pi, np.pi, self.n)[:-1]
        self.dx = self.x[1] - self.x[0]
        self.thresholds = np.array([0.036,0.101,0.168,0.233,0.298])*(self.p.w_x_scale**0.5)
        self.dt=0.01
        self.epsilon_vector=np.array([0.0025, 0.005, 0.0075, 0.01, 0.0125, 0.015, 0.0175, 0.02, 0.0225, 0.025])*(self.p.w_x_scale**0.5)

        

        if precompute:
            # precompute synaptic weights and weight convolution kernels
            self.weights = self._compute_weights()
            self.kernels = self._compute_kernels()

            # if parameters do not change, it can be efficient to read in established profiles
            # For example changing timescales of removal and facilitation would not affect the stationary profiles
            # If no profiles are read in then u_til is approximated numerically by deterministic simulation, and faciliation and removal profiles are based on A_i*u_til for A_i in A_states
            if (u_til is None) and (a_vec is None) and (qprof is None) and (rprof is None):
                self.Utilde, self.A_states, self.Q_Profs, self.R_Profs = self._compute_stationary_profiles()
            else:
                print("reading in stationary profile information")
                self.Utilde, self.A_states, self.Q_Profs, self.R_Profs = u_til, a_vec, qprof, rprof
            
            # precompute rolled von mises noise kernel
            print("computing noise kernel and coeffs")
            self.noise_kernel_rolled = self._compute_noise_kernel_rolled()
            self.noise_kernel_coeffs = self._compute_noise_kernel_coeffs()
            self.w_coeffs = self._compute_weight_kernel_coeffs()

            #Diffusion coefficients of the synaptic variable free case are computed as in Cihak & Kilpatrick (2024)
            self.diff_coeffs = self._compute_diffusioncoeffs_no_qr()
            #The amplitude vector to sweep over for potential landscapes is defined here
            self.amplitude_vec=np.linspace(0,0.5*(self.p.w_x_scale**0.5),2**10+1)
            #the step for the amplitude vector is needed for some integral computations
            self.dA = self.amplitude_vec[2] - self.amplitude_vec[1]
            #this is a factor applied to the potential landscape
            self.potential_factor=sum(self.Utilde**2)*self.dx
            #boundaries between states in the plastic free case are computed and used throughout
            self.boundaries=self._compute_separatrix_boundaries()
            
            #if the noise kernel and Utilde does not change you can set this factor to a constant to save on computation time
            #computes a factor utilized in computing the probability of escape from a potential well and transition times
            self.sigA=self._sigA_calc() 

            #reignition computations
            self.var_A_five = np.pi*self.epsilon_vector * (sum(self.noise_kernel_coeffs**2) + self.noise_kernel_coeffs[0]**2)
            self.tau_A_five = np.pi * self.epsilon_vector * sum([k * k * self.noise_kernel_coeffs[k]**2 for k in range(len(self.noise_kernel_coeffs))])
            self.Expected_Max=(np.sqrt(self.tau_A_five)*np.exp(-self.boundaries[0]**2/(2*self.var_A_five))/np.sqrt(self.var_A_five))
            self.MFPT_reignite=1/self.Expected_Max
            print("model setup complete")
    
    @staticmethod
    def weight_ker(amplitude, kappa, mode, x):
        '''
        Synaptic weight kernels are finite series approximations and
        Von-Mises-like. That is they are Von-Mises distributions that 
        are rescaled such that the peak value is chosen by the user "amplitude".
        Input: amplitude, synaptic footprint (where larger kappa implies narrower profiles), number of modes for the finite series, and spatial discretization.
        Output: synaptic weight kernel for excitatory or inhibitory population.
        '''
        dum=scp.special.i0(kappa)
        normdum=scp.special.i0(kappa)
        for i in range(1,mode+1):
            dum+=2*scp.special.iv(i,kappa)*np.cos(i*x)
            normdum+=2*scp.special.iv(i,kappa)
        return amplitude*dum/normdum
        
    def _compute_weights(self):
        '''
        Generates the spatial weight profiles.
        '''
            
        #Connectivity weight kernels
        weightse=self.weight_ker(1.5, 20/self.p.w_x_scale, 20, self.x) #Excitatory neuron contribution
        weightsi=self.weight_ker(0.5, 1/self.p.w_x_scale, 20, self.x) #Inhibitory neuron contribution
        weight_tot=weightse-weightsi #Effective weight kernel
        
        return {'w_tot': weight_tot }
    
    def _compute_kernels(self):
        '''
        Pre-rolls weights to create convolution kernels.
        '''
        shift = -int(len(self.x) / 2)
        return {k: np.roll(v, shift) for k, v in self.weights.items()}

    def _compute_noise_kernel_rolled(self, center=0):
        '''
        Creates the F(x) Von Mises filter
        '''
        noise_ker=self.weight_ker(1, 10, 20, self.x)
        kernel=noise_ker/(2*np.pi)

        shift = -int(len(self.x) / 2)
        kernel_rolled = np.roll(kernel, shift)
        return kernel_rolled

    @staticmethod
    def weight_coeff(amplitude, kappa, mode):
        '''
        Coefficients for the synaptic weight kernels utilized in finding stationary solutions
        as well as in amplitude evolution theory equations. 
        Input: amplitude, synaptic footprint (where larger kappa implies narrower profiles), 
        and number of modes for the finite series (should match the weight functions)
        Ouput: vector of the coefficients
        '''
        first=[scp.special.i0(kappa)]
        coeffs=first+[2*scp.special.iv(i,kappa) for i in range(1,mode+1)]
        normalize=sum(coeffs)
        return amplitude*np.array(coeffs)/normalize
        
    def _compute_weight_kernel_coeffs(self, center=0):
        '''
        Creates the weight kernel coefficients
        '''
        w_coeffs=self.weight_coeff(1.5,20/self.p.w_x_scale,20)-self.weight_coeff(0.5,1/self.p.w_x_scale,20)
        return w_coeffs
        
    def _compute_noise_kernel_coeffs(self, center=0):
        '''
        Creates the F(x) Von Mises filter coefficients for noise
        '''
        noise_coeffs=self.weight_coeff(1, 10, 20)
        return noise_coeffs / (2*np.pi)

    def _sigA_calc(self):
        '''
        Computes the calculation of sigA used in the blurring kernels
        '''
        correl_shifts = np.array([self.noise_correl(self.x[0], y) for y in self.x])
        n = len(self.x)
        
        idx = (np.arange(n)[:, None] + np.arange(n)) % n
        rolled_matrix = correl_shifts[idx] 
    
        
        U = self.Utilde
        total = np.sum(rolled_matrix * U[:, None] * U[None, :])
        
        DA = total * (self.dx**2) / (self.potential_factor**2)
        return DA

    @staticmethod
    def firing(u, thetas):
        '''
        Heaviside stairstep function.
        '''
        firing_output=0
        for th in thetas:
            firing_output+=np.where(u >= th, 0.2, 0.0)
        return firing_output

    @staticmethod
    def circular_conv(signal, kernel):
        '''
        Computes convolution via FFT.
        '''
        return np.real(ifft(fft(signal) * fft(kernel)))

    @staticmethod
    def Tophat(x, low, high):
        '''
        Defines the cue input profiles which are tophats
        Input: spatial domain x, lower and upper bounds of nonzero interval
        Output: Top-hat function returning 1 for x in [lower,upper] and 0 otherwise
        '''
        return np.where((low<=x)&(x<=high),1,0)

    def find_interfaces(self, x, profile, theta):
        '''
        Finds where the profile crosses the threshold via linear interpolation
        '''
        y = profile - theta
        dx=x[3]-x[2]
        # find indices where the profile crosses the threshold
        crossings = np.where(np.diff(np.sign(y)))[0]
        # linear interpolation for interface positions
        x_cross = x[crossings] + dx * (
            np.abs(y[crossings]) / np.abs(y[crossings + 1] - y[crossings])
        )
        return x_cross

    def noise_correl(self,z1,z2):
        '''
        The function defining the noise correlations
        '''
        noise_ker=self.weight_ker(1, 10, 20, self.x)/(2*np.pi)
        return np.sum(np.roll(noise_ker,-int(z1/self.dx))*np.roll(noise_ker,-int(z2/self.dx))) * self.dx

    def _compute_diffusioncoeffs_no_qr(self):
        '''
        Computes the diffusion coefficients in the absence of slow timescale parameters
        Needed for blur kernel calculations and subsequent calculations
        Internally used functions are not needed elsewhere and thus only defined locally
        '''
        def interfaces(x, U, thu, state):
            thvec=thu[:int(state)]
            pos_interface=[]
            for theta in thvec:
                interfaces_all=self.find_interfaces(self.x,U,theta)
                pos_interface+=[max(interfaces_all)]
            return np.array(pos_interface)
        def U_deriv(intervec,weight_coeffs,thu):
            N=len(thu)
            M=len(weight_coeffs)
            Uprim=[]
            for interface in intervec:
                Uprim+=[(2 /N) * sum([weight_coeffs[i] * np.sin(i * interface) * sum([np.sin(i*infc) for infc in intervec]) for i in range(1,M)])]
            return np.array(Uprim)

        center_diffusion=[]

        #Level 1 bump
        inter=interfaces(self.x,self.A_states[0]*self.Utilde,self.thresholds,1)
        Uprime=U_deriv(inter, self.w_coeffs, self.thresholds)
        numerator=sum([sum([(self.noise_correl(inter[i],inter[j])-self.noise_correl(inter[i],-inter[j])) for j in range(len(inter))]) for i in range(len(inter))])
        denominator=sum([Uprime[i] for i in range(len(inter))])
        center_diffusion+=[0.5*numerator/denominator**2]

        #Level 2 bump
        inter=interfaces(self.x,self.A_states[1]*self.Utilde,self.thresholds,2)
        Uprime=U_deriv(inter, self.w_coeffs, self.thresholds)
        numerator=sum([sum([(self.noise_correl(inter[i],inter[j])-self.noise_correl(inter[i],-inter[j]))
                                                     for j in range(len(inter))]) 
               for i in range(len(inter))])
        denominator=sum([Uprime[i] for i in range(len(inter))])
        center_diffusion+=[0.5*numerator/denominator**2]

        #Level 3 bump
        inter=interfaces(self.x,self.A_states[2]*self.Utilde,self.thresholds,3)
        Uprime=U_deriv(inter, self.w_coeffs, self.thresholds)
        numerator=sum([sum([(self.noise_correl(inter[i],inter[j])-self.noise_correl(inter[i],-inter[j]))
                                                     for j in range(len(inter))]) 
               for i in range(len(inter))])
        denominator=sum([Uprime[i] for i in range(len(inter))])
        center_diffusion+=[0.5*numerator/denominator**2]

        #Level 4 bump
        inter=interfaces(self.x,self.A_states[3]*self.Utilde,self.thresholds,4)
        Uprime=U_deriv(inter, self.w_coeffs, self.thresholds)
        numerator=sum([sum([(self.noise_correl(inter[i],inter[j])-self.noise_correl(inter[i],-inter[j]))
                                                     for j in range(len(inter))]) 
               for i in range(len(inter))])
        denominator=sum([Uprime[i] for i in range(len(inter))])
        center_diffusion+=[0.5*numerator/denominator**2]

        #Level 5 bump
        inter=interfaces(self.x,self.A_states[4]*self.Utilde,self.thresholds,5)
        Uprime=U_deriv(inter, self.w_coeffs, self.thresholds)
        numerator=sum([sum([(self.noise_correl(inter[i],inter[j])-self.noise_correl(inter[i],-inter[j]))
                                                     for j in range(len(inter))]) 
               for i in range(len(inter))])
        denominator=sum([Uprime[i] for i in range(len(inter))])
        center_diffusion+=[0.5*numerator/denominator**2]

        return center_diffusion
    
    def blur_kernel(self, eps, state: int, tau, modifier=1):
        '''
        generates blur kernels needed to adjust the slower timescale variable profiles
        this is dependent on the amplitude state which will have different diffusion coefficients
        '''
        shift = -int(len(self.x) / 2)
        sigma=modifier*(eps * tau * self.diff_coeffs[state])**0.5
        blur_unrolled = np.exp(-(self.x**2) / (2 * (sigma**2))) / ((2*np.pi*(sigma**2))**0.5)
        blur_rolled = np.roll(blur_unrolled, shift)
        return blur_rolled
        

    def _compute_separatrix_boundaries(self):
        '''
        Determines the boundaries used for separating the potential wells in the potential landscape. 
        Takes in the stationary amplitude states found without plasticity. 
        '''
        k = self.kernels
        conv_step=self.dx*self.dx/self.potential_factor
        convolution_vec=np.array([sum(self.circular_conv(self.firing(A*self.Utilde, self.thresholds), k['w_tot'])*self.Utilde)*conv_step for A in self.amplitude_vec])
        amp_soln = self.find_interfaces(self.amplitude_vec,convolution_vec-self.amplitude_vec,0)
        return amp_soln[1::2]
        
    def GA_calculation(self, Ps):
        '''
        Computes G(A,q,r). Given the additive nature of q+r we combine these as Ps for each level
        '''
        k = self.kernels
        conv_step = (self.dx ** 2) / self.potential_factor
        P0, P1, P2, P3, P4, P5 = Ps
        A_vec = self.amplitude_vec
        B = self.boundaries
    
        
        multipliers = np.ones_like(A_vec)[:, None]+np.zeros(len(self.x))  
        
        mask0 = (A_vec <= B[0])
        mask1 = (A_vec > B[0]) & (A_vec <= B[1])
        mask2 = (A_vec > B[1]) & (A_vec <= B[2])
        mask3 = (A_vec > B[2]) & (A_vec <= B[3])
        mask4 = (A_vec > B[3]) & (A_vec <= B[4])
        mask5 = (A_vec > B[4])
    
        multipliers[mask0] = P0
        multipliers[mask1] = P1
        multipliers[mask2] = P2
        multipliers[mask3] = P3
        multipliers[mask4] = P4
        multipliers[mask5] = P5
    
    
        firing_matrix = self.firing(A_vec[:, None] * self.Utilde, self.thresholds)
        
        scaled_firing = multipliers * firing_matrix
    
        conv_out = np.array([self.circular_conv(row, k['w_tot']) for row in scaled_firing])
        
        landscape = np.sum(conv_out * self.Utilde, axis=1) * conv_step
        return landscape

    def potential_landscape(self, GA):
        '''
        Using GA to compute the potential landscape
        '''
        A_vec = self.amplitude_vec
        core_array = A_vec - GA
        
        landscape = self.dA * np.cumsum(core_array)
        return landscape.tolist()

    def probability_escape_low_v_high(self, eps, state: int, low_bound, high_bound, GA, A_vec):
        sigma = eps * self.sigA
        Ast = self.A_states[state]
        
        cumsum_g = np.cumsum(GA) * self.dA
        integral = (-A_vec**2 + low_bound**2 + 2 * cumsum_g) / sigma
        
        psi_vals = np.exp(integral)
        psi_inv_vals = 1.0 / psi_vals

        mask_low_high = (A_vec >= low_bound) & (A_vec <= high_bound)
        mask_ast_high = (A_vec >= Ast)       & (A_vec <= high_bound)
        mask_low_ast  = (A_vec >= low_bound) & (A_vec <= Ast)

        denom = np.sum(psi_inv_vals[mask_low_high]) * self.dA
        
        if denom == 0: 
            return 0.0, 0.0
            
        low_end = (np.sum(psi_inv_vals[mask_ast_high]) * self.dA) / denom
        high_end = (np.sum(psi_inv_vals[mask_low_ast]) * self.dA) / denom
        
        return low_end, high_end


    def transitiontime_theory(self, eps, state: int, low, high, GAvec, A_vec):
        '''
        This function determines the transition time / escape time from a well.
        '''
        sigma = eps * self.sigA
        Ast = self.A_states[state]

        cumsum_g = np.cumsum(GAvec) * self.dA
        integral = (-A_vec**2 + low**2 + 2 * cumsum_g) / sigma
        
        psi_vals = np.exp(integral)
        psi_inv_vals = 1.0 / psi_vals

        mask_low_high = (A_vec >= low) & (A_vec <= high)
        mask_low_ast  = (A_vec >= low) & (A_vec <= Ast)
        mask_ast_high = (A_vec >= Ast) & (A_vec <= high)

        denom_int_psi_inv = np.sum(psi_inv_vals[mask_low_high]) * self.dA
        if denom_int_psi_inv == 0:
            return 0.0
            
        int_psi_inv_low_ast = np.sum(psi_inv_vals[mask_low_ast]) * self.dA
        int_psi_inv_ast_high = np.sum(psi_inv_vals[mask_ast_high]) * self.dA

        
        psi_lh = psi_vals[mask_low_high]
        psi_inv_lh = psi_inv_vals[mask_low_high]
        inner_cumsum_lh = np.cumsum(psi_lh) * self.dA
        
       
        nested_building_block = psi_inv_lh * inner_cumsum_lh
        
        A_vec_lh = A_vec[mask_low_high]
        mask_nested1 = (A_vec_lh >= Ast) & (A_vec_lh <= high)
        nested_int1 = np.sum(nested_building_block[mask_nested1]) * self.dA

        mask_nested2 = (A_vec_lh >= low) & (A_vec_lh <= Ast)
        nested_int2 = np.sum(nested_building_block[mask_nested2]) * self.dA

        numerator = (int_psi_inv_low_ast * nested_int1 - int_psi_inv_ast_high * nested_int2) * (2.0 / sigma)
        
        return numerator / denom_int_psi_inv

    def intertrial_u_q_r_profiles(self, start_state: int, noise_eps, reignite, tend=600, trial_time=130):
        '''
        This function determines the profiles for u, q, and r at the end of the intertrial time. 
        This function ONLY returns the profiles for u, q, and r at the end of the intertrial.
        '''
        dt_EM = 0.01
        A_vec = self.amplitude_vec
        B = self.boundaries
        dtq = dt_EM / self.p.tau_q
        dtr = dt_EM / self.p.tau_r
        bounds = np.append(self.boundaries, self.amplitude_vec[-1])
        A_and_forget = np.insert(self.A_states, 0, 0)
        index_curr = start_state
    
        states_arr = np.array([0, 1, 2, 3, 4, 5], dtype=float)
    
        masks = [
            (A_vec > B[0]) & (A_vec <= B[1]),
            (A_vec > B[1]) & (A_vec <= B[2]),
            (A_vec > B[2]) & (A_vec <= B[3]),
            (A_vec > B[3]) & (A_vec <= B[4]),
            (A_vec > B[4])
        ]
        Q_blurred = [np.zeros(len(self.x))]
        R_blurred = [np.ones(len(self.x))]
        BlurQs = [self.blur_kernel(noise_eps, i, self.p.tau_q) * self.dx for i in range(5)]
        BlurRs = [self.blur_kernel(noise_eps, i, self.p.tau_r) * self.dx for i in range(5)]
        for i in range(5):
            Q_blurred.append(self.circular_conv(self.Q_Profs[i], BlurQs[max([index_curr-1,0])]))
            R_blurred.append(self.circular_conv(self.R_Profs[i], BlurRs[i]))
    
        R_curr = np.ones(len(self.x))
        Rs = list(R_blurred)  
        GR = 0

        Q_curr = Q_blurred[index_curr] * (1 - np.exp(-trial_time / self.p.tau_q))
        Qs = [Q_curr+Rss for Rss in Rs]
        
        Qs[index_curr] = Qs[index_curr] + R_curr - Rs[index_curr]

        rate_matrix = np.zeros((6, 6))
    
        def update_rate_matrix(QR_curr):
            
            escapes = [reignite]
            GA_curr = self.GA_calculation(QR_curr)
            
            for i in range(5):
                escapes.append(self.transitiontime_theory(noise_eps, i, bounds[i], bounds[i+1], GA_curr[masks[i]], A_vec[masks[i]]))
            
            probL = []
            probH = []
            for i in range(5):
                dummy = self.probability_escape_low_v_high(noise_eps, i, bounds[i], bounds[i+1], GA_curr[masks[i]], A_vec[masks[i]])
                probL.append(dummy[0])
                probH.append(dummy[1])
            for i in range(len(escapes)):
                #if any upper level states become instantaneous they are marked as such and only non-instantaneous states are updated
                if escapes[i]!=0:
                    k=i

            rate_matrix = np.zeros((k+1, k+1))
    
            rate_matrix[0, 0], rate_matrix[0, 1] = -1 / escapes[0], 1 / escapes[0] #Use non-absorbing state to capture reignition dynamics
            
            for i in range(1, k):
                rate_matrix[i, i-1] = probL[i-1] / escapes[i]
                rate_matrix[i, i]   = -1 / escapes[i]
                rate_matrix[i, i+1] = probH[i-1] / escapes[i]
            rate_matrix[k, k-1], rate_matrix[k, k] = 1 / escapes[k], -1 / escapes[k]
            valid_states=k
            return rate_matrix, valid_states
    
        rate_matrix, valid = update_rate_matrix(Qs)
    
        dist_0 = np.zeros(valid+1)
        dist_0[start_state] = 1
    
        nt = int(tend / dt_EM)
    
        for k in tqdm(range(nt)):
            
            dist_0[0:valid+1] += dt_EM * (dist_0[0:valid+1] @ rate_matrix)
            
            meanindex = np.dot(states_arr, dist_0)
            varindex = np.dot((states_arr - meanindex) ** 2, dist_0)
            
            current_rint = int(min(np.rint(meanindex),5))
            index_curr = current_rint
            
            Q_curr += (-Q_curr + Q_blurred[index_curr]) * dtq
            R_curr += (-R_curr + R_blurred[index_curr]) * dtr

            Q_blurred = [np.zeros(len(self.x))]
            for i in range(5):
                Q_blurred.append(self.circular_conv(self.Q_Profs[i], BlurQs[max([index_curr-1,0])]))

            Qs = [Q_curr+Rss for Rss in Rs]
            Qs[index_curr] = Qs[index_curr] + R_curr - Rs[index_curr]
            if (((k+1)*dt_EM)%1==0):
                # Recompute Bottleneck Matrix
                rate_matrix, valid = update_rate_matrix(Qs)
        
        return (A_and_forget[index_curr])*self.Utilde, Q_curr, R_curr
    
    def dynamics_time_to_forget(self, start_state: int, noise_eps, reignite, tracking='ave', tend=600, trial_time=100, zero_state_absorb=False):
        '''
        This function tracks the dynamics over the intertrial. The tracking can be changed to examine the lower 
        '''
        dt_EM = 0.01
        A_vec = self.amplitude_vec
        B = self.boundaries
        dtq = dt_EM / self.p.tau_q
        dtr = dt_EM / self.p.tau_r
        bounds = np.append(self.boundaries, self.amplitude_vec[-1])
        A_and_forget = np.insert(self.A_states, 0, 0)
        index_curr = start_state
        forgotten_time = np.nan
        has_been_forgotten = False
    
        states_arr = np.array([0, 1, 2, 3, 4, 5], dtype=float)
    
        masks = [
            (A_vec > B[0]) & (A_vec <= B[1]),
            (A_vec > B[1]) & (A_vec <= B[2]),
            (A_vec > B[2]) & (A_vec <= B[3]),
            (A_vec > B[3]) & (A_vec <= B[4]),
            (A_vec > B[4])
        ]
        Q_blurred = [np.zeros(len(self.x))]
        R_blurred = [np.ones(len(self.x))]
        BlurQs = [self.blur_kernel(noise_eps, i, self.p.tau_q) * self.dx for i in range(5)]
        BlurRs = [self.blur_kernel(noise_eps, i, self.p.tau_r) * self.dx for i in range(5)]
        for i in range(5):
            Q_blurred.append(self.circular_conv(self.Q_Profs[i], BlurQs[max([index_curr-1,0])]))
            R_blurred.append(self.circular_conv(self.R_Profs[i], BlurRs[i]))
    
        R_curr = np.ones(len(self.x))
        Rs = list(R_blurred)
        
        Q_curr = Q_blurred[index_curr] * (1 - np.exp(-trial_time / self.p.tau_q))
        Qs = [Q_curr+Rss for Rss in Rs]

        Qs[index_curr] = Qs[index_curr] + R_curr - Rs[index_curr]
        
        rate_matrix = np.zeros((6, 6))
    
        def update_rate_matrix(QR_curr):
            
            escapes = [reignite]
            GA_curr = self.GA_calculation(QR_curr)
            
            for i in range(5):
                escapes.append(self.transitiontime_theory(noise_eps, i, bounds[i], bounds[i+1], GA_curr[masks[i]], A_vec[masks[i]]))
            
            probL = []
            probH = []
            for i in range(5):
                dummy = self.probability_escape_low_v_high(noise_eps, i, bounds[i], bounds[i+1], GA_curr[masks[i]], A_vec[masks[i]])
                probL.append(dummy[0])
                probH.append(dummy[1])
            for i in range(len(escapes)):
                #if any upper level states become instantaneous they are marked as such and only non-instantaneous states are updated
                if escapes[i]!=0:
                    k=i

            rate_matrix = np.zeros((k+1, k+1))
            if zero_state_absorb:
                rate_matrix[0, 0], rate_matrix[0, 1] = 0, 0 #Use an absorbing state to capture the time to hit the zero state
            if not(zero_state_absorb):
                rate_matrix[0, 0], rate_matrix[0, 1] = -1 / escapes[0], 1 / escapes[0] #Use non-absorbing state to capture reignition dynamics
            
            for i in range(1, k):
                rate_matrix[i, i-1] = probL[i-1] / escapes[i]
                rate_matrix[i, i]   = -1 / escapes[i]
                rate_matrix[i, i+1] = probH[i-1] / escapes[i]
            rate_matrix[k, k-1], rate_matrix[k, k] = 1 / escapes[k], -1 / escapes[k]
            valid_states=k
            return rate_matrix, valid_states
    
        rate_matrix, valid = update_rate_matrix(Qs)
    
        dist_0 = np.zeros(valid+1)
        dist_0[start_state] = 1
    
        nt = int(tend / dt_EM)
        dist_n = np.zeros((6, nt))
        mean_n = np.zeros(nt)
        var_n = np.zeros(nt)
        expected_state = np.zeros(nt)

        index_track = [index_curr]*nt
        R_track = [np.min(R_curr)]*nt
        Q_curr = Q_blurred[index_curr] * (1 - np.exp(-100 / self.p.tau_q))
        Q_track = [np.max(Q_curr)]*nt
    
        for k in tqdm(range(nt)):
            
            dist_0[0:valid+1] += dt_EM * (dist_0[0:valid+1] @ rate_matrix)
            meanindex = np.dot(states_arr, dist_0)
            varindex = np.dot((states_arr - meanindex) ** 2, dist_0)
            
            current_rint = int(min(np.rint(meanindex),5)) #the rounding should never surpass state 5
            expected_state[k] = current_rint
            
            if tracking == 'ave':
                index_curr = current_rint
            elif tracking == 'low':
                index_curr = int(max(np.rint(meanindex-np.sqrt(varindex)),0))
            elif tracking == 'high':
                index_curr = int(min(np.rint(meanindex+np.sqrt(varindex)),5))
            
            index_track[k]=index_curr

            if (index_track[k-1]!=0) and (index_curr==0):
                if not(has_been_forgotten):
                    forgotten_time=k*dt_EM
                    has_been_forgotten=True
            # Calculate stats
            m_n = (np.dot(A_and_forget, dist_0))
            v_n = (np.dot((A_and_forget - m_n) ** 2, dist_0))
            mean_n[k] = m_n.sum()
            var_n[k] = v_n.sum()
            dist_n[:, k] = dist_0
    
            # Dynamics Update
            Q_curr += (-Q_curr + Q_blurred[index_curr]) * dtq
            R_curr += (-R_curr + R_blurred[index_curr]) * dtr
            

            R_track[k]=(R_curr.min())
            Q_track[k]=(Q_curr.max())

            Q_blurred = [np.zeros(len(self.x))]
            for i in range(5):
                Q_blurred.append(self.circular_conv(self.Q_Profs[i], BlurQs[max([index_curr-1,0])]))
                
            
            Qs = [Q_curr+Rss for Rss in Rs]
            Qs[index_curr] = Qs[index_curr] + R_curr - Rs[index_curr]
            if (((k+1)*dt_EM)%1==0):
                rate_matrix, valid = update_rate_matrix(Qs)
            
            if zero_state_absorb:
                if has_been_forgotten:
                    break
        
        return Q_track, R_track, mean_n, var_n, dist_n, expected_state, forgotten_time


    def sims_A_state_sorting(self, file, trial_dur=100, t_end=600, tol=0.001):
        '''
        sorts simulation readings into proportions within a given state in time for comparison with theory
        file is read in with time across columns and simulation instances across rows
        '''
        nt=int((trial_dur+t_end)/self.dt)
        timey=np.linspace(0,(trial_dur+t_end),nt)/100-trial_dur/100
        trial_num=len(file)
        #considers intertrial time hence the offset
        offset = int(trial_dur / self.dt)
        num_steps = len(timey[timey >= 0])
        B = self.boundaries-tol
        prop1=[]
        prop2=[]
        prop3=[]
        prop4=[]
        prop5=[]
        prop0=[]
        for j in tqdm(range(num_steps)):
            #reads in the amplitude information
            A = file[:, j + offset]
            
            # Compute counts
            forget = np.sum(A < B[0])
            survive1 = np.sum((A >= B[0]) & (A < B[1]))
            survive2 = np.sum((A >= B[1]) & (A < B[2]))
            survive3 = np.sum((A >= B[2]) & (A < B[3]))
            survive4 = np.sum((A >= B[3]) & (A < B[4]))
            survive5 = np.sum(A >= B[4])
            
            # Appends calculated proportions
            prop1.append(survive1 / trial_num)
            prop2.append(survive2 / trial_num)
            prop3.append(survive3 / trial_num)
            prop4.append(survive4 / trial_num)
            prop5.append(survive5 / trial_num)
            prop0.append(forget / trial_num)

        return prop0, prop1, prop2, prop3, prop4, prop5


    def generate_correlated_noise(self, rng=None):
        '''
        Generates correlated noise vector using RNG.
        '''
        if rng is None:
            rng = np.random.default_rng()
        white_noise = rng.normal(0, 1.0, size=len(self.x))

        return (self.circular_conv(white_noise, self.noise_kernel_rolled)) * np.sqrt(self.dx)

    def scale_firing(self, prof, scale, center_idx):
        '''
        A function for scaling the firing when exploring changes in the reach in removal mechanisms
        The function is shifted to zero via the center shift, recast using linear interpolation, then shifted back in the end.
        '''
        len_prof = len(prof)
        new_len = int(round(len_prof * scale))
        zero_idx = (len_prof // 2)
        # Handles the scale =0 case...which should not occur
        if new_len < 1:
            new_len = 1 
    
        x_old = np.linspace(0, len_prof, num=len_prof)
        x_new = np.linspace(0, len_prof, num=new_len)
        prof_shift = np.roll(prof, zero_idx-center_idx)
        expanded = np.interp(x_new, x_old, prof_shift)
    
        #center-cropping or padding on the ring
        if scale >= 1:
            start = (new_len - len(prof)) // 2
            result = expanded[start : start + len(prof)]
        else:
            pad_total = len(prof) - new_len
            pad_left = pad_total // 2
            pad_right = pad_total - pad_left
            result = np.pad(expanded, (pad_left, pad_right), mode='constant', constant_values=expanded[-1])
    
        return np.roll(result,-zero_idx+center_idx)



    def bias_theory(self, u_ghost=None, q_ghost=None, r_ghost=None, r_stretch=1, q_stretch=1, t_delay=90, cue_shift=0.02, cue_time=40, num_center_shifts = 51, xlimit=180):
        '''
        given the ghosts u, q, and r, the bias curves are computed to the resolution given in the num_center_shifts
        '''
        centershifts=np.linspace(-xlimit*np.pi/180,xlimit*np.pi/180,num_center_shifts)
        cues_array=np.array([2*self.Tophat(self.x-centershifts[n], -0.02, 0.02)+cue_shift for n in range(num_center_shifts)])
        bias=[]
        cues_cens=[]
        for i in tqdm(range(num_center_shifts)):
            input_prof=cues_array[i]
            I0=[input_prof]*int(cue_time/self.dt)+[np.zeros(len(self.x))]*int((t_delay)/self.dt)
            cue_position = centershifts[i]
            cues_cens+=[cue_position]
            ufinal, rfinal, qfinal = self.simulate_no_noise_end_prof_trial_only(I0, u_init=u_ghost, q_init=q_ghost, r_init=r_ghost, r_scale=r_stretch, q_scale=q_stretch, t_end=t_delay+cue_time)
            center_u=self.x[np.argmax(ufinal)]
            bias += [cue_position - center_u]
        return cues_cens, bias
    
    def simulate_no_noise_end_prof_trial_only(self, I_input, u_init=None, q_init=None, r_init=None, r_scale=1,q_scale=1, t_end=100):
        '''
        Simulates the full model with no noise only for a single trial. There is no intertrial period for the bias theory so the removal is only expected to decay
        '''
        steps = int(t_end / self.dt)

        # initial state for excitatory and synaptic variables
        U = u_init.copy() if u_init is not None else np.zeros_like(self.x)
        Q = q_init.copy() if q_init is not None else np.zeros_like(self.x)
        R = r_init.copy() if r_init is not None else np.ones_like(self.x)

        k = self.kernels

        for i in range(steps):
            current_time = i * self.dt
            
            fU = self.firing(U, self.thresholds)
            drive_E = (Q+R) * fU + I_input[i]

            conv = self.circular_conv(drive_E, k['w_tot'])

            dU = -U + self.dx * (conv)
            dQ = (-Q + self.p.beta * (self.p.q0-Q)*fU) / self.p.tau_q
            dR = (1-R) / self.p.tau_r

            
            U += self.dt * dU
            Q += self.dt * dQ
            R += self.dt * dR

        return U, Q, R
        
    def simulate_no_noise_trial_only(self, I_input, u_init=None, q_init=None, r_init=None, r_scale=1, t_end=100):
        '''
        Simulates the full model with no noise only for a single trial. There is no intertrial period for the bias theory so the removal is only expected to decay. Tracks profiles throughout.
        '''
        steps = int(t_end / self.dt)

        # initial state for excitatory and synaptic variables
        U = u_init.copy() if u_init is not None else np.zeros_like(self.x)
        Q = q_init.copy() if q_init is not None else np.zeros_like(self.x)
        R = r_init.copy() if r_init is not None else np.ones_like(self.x)

        # store full spatiotemporal trajectories
        res_U = np.zeros((len(self.x), steps))
        res_Q = np.zeros((len(self.x), steps))
        res_R = np.ones((len(self.x), steps))

        k = self.kernels

        sqrt_dt = np.sqrt(self.dt)

        for i in range(steps):
            current_time = i * self.dt
            
            # firing rates at current thresholds
            fU = self.firing(U, self.thresholds)
            if r_scale!=1:
                fR = self.scale_firing(fU,r_scale)
            else:
                fR = fU

            drive_E = (Q+R) * fU + I_input[i]

            conv = self.circular_conv(drive_E, k['w_tot'])

            # dynamic update
            dU = -U + self.dx * (conv)
            dQ = (-Q + self.p.beta * (self.p.q0-Q) * fU) / self.p.tau_q
            dR = (1-R) / self.p.tau_r
            
            U += self.dt * dU
            Q += self.dt * dQ
            R += self.dt * dR

            res_U[:, i] = U
            res_Q[:, i] = Q
            res_R[:, i] = R

        return res_U, res_Q, res_R
    


    def simulate_noise_centers(self, I_input, eps_vector, u_init=None, q_init=None, r_init=None, t_end=100, r_scale=1):
        '''
        Simulates the full model with noise only tracking centers of u.
        '''
        steps = int(t_end / self.dt)     

        # initialize independent generator
        rng = np.random.default_rng()

        # initial states
        U = u_init.copy() if u_init is not None else np.zeros_like(self.x)
        Q = q_init.copy() if q_init is not None else np.zeros_like(self.x)
        R = r_init.copy() if r_init is not None else np.ones_like(self.x)

        # store the centers
        res_U = np.zeros(steps)

        k = self.kernels

        # euler-maruyama noise scaling constants
        sqrt_dt = np.sqrt(self.dt)
        sqrt_eps = np.sqrt(eps_vector)

        for i in range(steps):
            current_time = i * self.dt
            
            # heaviside firing rates at current thresholds
            fU = self.firing(U, self.thresholds)

            drive_E = (Q+R) * fU + I_input[i]
            if r_scale!=1:
                fR = self.scale_firing(fU,r_scale,np.argmax(U))
            else:
                fR = fU

            if eps_vector[i]>0.001:
                dR = (1-R - (self.p.alpha*R*fR)) / self.p.tau_r
            else:
                dR = (1-R) / self.p.tau_r

            # feedback
            conv = self.circular_conv(drive_E, k['w_tot'])

            # dynamics 
            dU = -U + self.dx * (conv)
            dQ = (-Q + self.p.beta * (self.p.q0-Q)*fU) / self.p.tau_q
            
            
            #Noise
            if eps_vector[i]!=0:
                noise_field_U = self.generate_correlated_noise()
                U += self.dt * dU + sqrt_dt * (eps_vector[i]**0.5) * noise_field_U
            else:
                U += self.dt * dU
                
            Q += self.dt * dQ
            R += self.dt * dR

            res_U[i] = self.x[np.argmax(U)]

        return res_U
        
    def simulate_noise(self, I_input, eps_vector, u_init=None, q_init=None, r_init=None, t_end=100, r_scale=1):
        '''
        Simulates the full model with noise, track profiles throughout.
        '''
        steps = int(t_end / self.dt)

        # initialize independent generator
        rng = np.random.default_rng()

        # initial states
        U = u_init.copy() if u_init is not None else np.zeros_like(self.x)
        Q = q_init.copy() if q_init is not None else np.zeros_like(self.x)
        R = r_init.copy() if r_init is not None else np.ones_like(self.x)

        # store full spatiotemporal trajectories
        res_U = np.zeros((len(self.x), steps))
        res_Q = np.zeros((len(self.x), steps))
        res_R = np.ones((len(self.x), steps))

        k = self.kernels

        # euler-maruyama noise scaling constants
        sqrt_dt = np.sqrt(self.dt)
        sqrt_eps = np.sqrt(eps_vector)

        for i in range(steps):
            current_time = i * self.dt
            
            # heaviside firing rates at current thresholds
            fU = self.firing(U, self.thresholds)

            drive_E = (Q+R) * fU + I_input[i]
            if r_scale!=1:
                fR = self.scale_firing(fU,r_scale,np.argmax(U))
            else:
                fR = fU

            if eps_vector[i]>0.001:
                dR = (1-R - (self.p.alpha*R*fR)) / self.p.tau_r
            else:
                dR = (1-R) / self.p.tau_r

            # feedback
            conv = self.circular_conv(drive_E, k['w_tot'])

            # dynamics 
            dU = -U + self.dx * (conv)
            dQ = (-Q + self.p.beta * (self.p.q0-Q)*fU) / self.p.tau_q
            
            
            #noise
            if eps_vector[i]!=0:
                noise_field_U = self.generate_correlated_noise()
                U += self.dt * dU + sqrt_dt * (eps_vector[i]**0.5) * noise_field_U
            else:
                U += self.dt * dU
                
            Q += self.dt * dQ
            R += self.dt * dR

            res_U[:, i] = U
            res_Q[:, i] = Q
            res_R[:, i] = R

        return res_U, res_Q, res_R

    def _compute_stationary_profiles(self):
        '''
        Computes U_tilde,Amplitude States, and Stationary Q and R profiles via numerical simulation without noise over trial of 2s. The amplitudes are obtained via simulation with no plasticity
        '''
        print('simulating to obtain stable stationary profiles')
        steps = int(200 / self.dt)

        # initializing
        U = np.zeros_like(self.x)
        Q = np.zeros_like(self.x)
        R = np.ones_like(self.x)

        k = self.kernels

        #A simple input to drive to the max amplitude state
        I_input=[1]*int(40/self.dt)+[0]*int(steps-40/self.dt)

        for i in range(steps):
            # firing
            fU = self.firing(U, self.thresholds)

            drive_E = fU + I_input[i]*(2*(self.p.w_x_scale**0.5)*self.Tophat(self.x,-0.02, 0.02)+0.006)

            conv = self.circular_conv(drive_E, k['w_tot'])

            # deterministic dynamic update no q,r
            dU = -U + self.dx * (conv)
            U += self.dt * dU
    
        Utilde = U/np.max(U)
        A5=np.max(U)
        Q5=self.p.beta * self.p.q0 * fU/(1 + self.p.beta  *fU)
        
        R5=1 / (1 + self.p.alpha * fU)

        # initializing bumps between thresholds
        U = Utilde * (self.thresholds[0] + self.thresholds[1]) / 2
        Q = np.zeros_like(self.x)
        R = np.ones_like(self.x)

        for i in range(steps):
            
            # firing rate
            fU = self.firing(U, self.thresholds)

            drive_E = fU

            conv = self.circular_conv(drive_E, k['w_tot'])

            dU = -U + self.dx * (conv)

            U += self.dt * dU

        A1=np.max(U)
        Q1=self.p.beta * self.p.q0 * fU/(1 + self.p.beta  * fU)
        R1=1 / (1 + self.p.alpha * fU)
        
         # initializing bumps between thresholds
        U = Utilde * (self.thresholds[1] + self.thresholds[2]) / 2
        Q = np.zeros_like(self.x)
        R = np.ones_like(self.x)
        for i in range(steps):
            
            fU = self.firing(U, self.thresholds)

            drive_E = fU

            conv = self.circular_conv(drive_E, k['w_tot'])

            dU = -U + self.dx * (conv)

            U += self.dt * dU
        A2=np.max(U)
        Q2=self.p.beta * self.p.q0 * fU/(1 + self.p.beta  *fU)
        R2=1 / (1 + self.p.alpha * fU)

         # initializing bumps between thresholds
        U = Utilde * (self.thresholds[2] + self.thresholds[3]) / 2
        Q = np.zeros_like(self.x)
        R = np.ones_like(self.x)
        for i in range(steps):
            
            fU = self.firing(U, self.thresholds)

            drive_E = fU

            conv = self.circular_conv(drive_E, k['w_tot'])

            dU = -U + self.dx * (conv)

            U += self.dt * dU
        A3=np.max(U)
        Q3=self.p.beta * self.p.q0 * fU/(1 + self.p.beta  *fU)
        R3=1 / (1 + self.p.alpha * fU)

         # initializing bumps between thresholds
        U = Utilde * (self.thresholds[3] + self.thresholds[4]) / 2
        Q = np.zeros_like(self.x)
        R = np.ones_like(self.x)
        for i in range(steps):
            
            fU = self.firing(U, self.thresholds)

            drive_E = fU 

            conv = self.circular_conv(drive_E, k['w_tot'])

            dU = -U + self.dx * (conv)
            U += self.dt * dU

        A4=np.max(U)
        Q4=self.p.beta * self.p.q0 * fU/(1 + self.p.beta  *fU)
        R4=1 / (1 + self.p.alpha * fU)

        Ampl_vec=[A1,A2,A3,A4,A5]
        Q_Profs=[Q1,Q2,Q3,Q4,Q5]
        R_Profs=[R1,R2,R3,R4,R5]
        print('stationary profiles successfully obtained')
        return Utilde, Ampl_vec, Q_Profs, R_Profs

class DataReProcessing:
    '''
    Handles the reproccessing of data from referenced experiments for comparison to the theory to the best of our ability
    '''
    def __init__(self, model: MetaStableNeuronModel):
        self.model = model

    @staticmethod
    def pascucci_process_cvs(readin_path, readout_path, experiment=1, save_output=True):
        '''
        Inputs csv files obtained opensource from Pascucci et al 2019.
        Cleans and filters data, applying iterative Grubbs' test WITHIN each observer's trial errors.
        '''
        data = pd.read_csv(readin_path)
    
        # Iterative Grubbs' test returning indices of outlier trials
        def get_grubbs_outliers_indices(series, alpha=0.05):
            '''
            Calculates Grubbs' test and returns a list of indices
            corresponding to outliers
            '''
            outlier_indices = []
            clean_series = series.copy()
    
            while len(clean_series) >= 3:
                N = len(clean_series)
                mean_val = clean_series.mean()
                std_val = clean_series.std(ddof=1)
    
                if pd.isna(std_val) or std_val == 0:
                    break
    
                abs_diff = np.abs(clean_series - mean_val)
                max_idx = abs_diff.idxmax()
                G_stat = abs_diff[max_idx] / std_val
    
                t_crit = stats.t.ppf(1 - alpha / (2 * N), df=N - 2)
                G_crit = ((N - 1) / np.sqrt(N)) * np.sqrt(t_crit**2 / (N - 2 + t_crit**2))
    
                if G_stat > G_crit:
                    outlier_indices.append(max_idx)
                    clean_series = clean_series.drop(max_idx)
                else:
                    break
    
            return outlier_indices
    
        def filter_outliers_by_observer(df, alpha=0.05):
            '''
            Applies Grubbs' test to error values per observer and drops outlier trial rows.
            '''
            outlier_row_indices = []
            
            for observer_id, group in df.groupby('observer'):
                outliers = get_grubbs_outliers_indices(group['error'], alpha=alpha)
                outlier_row_indices.extend(outliers)
                
            clean_df = df.drop(index=outlier_row_indices).copy()
            return clean_df, len(outlier_row_indices)
    
        #Filtering and processing for experiment 3
        if experiment == 3:
            datacolumns = ['orientation', 'reported', 'rt']
            for col in datacolumns:
                data[col] = pd.to_numeric(data[col], errors='coerce')
    
            # Errors bounded to [-90, 90] degrees
            orig_error = data['orientation'] - data['reported']
            data['error'] = (orig_error + 90) % 180 - 90
            
    
            # Previous trial metrics grouped per observer
            data['prev_orientation'] = data.groupby('observer')['orientation'].shift(1)
            data['dist_from_prev'] = (data['orientation'] - data['prev_orientation'] + 90) % 180 - 90
            data['prev_condition'] = data.groupby('observer')['condition'].shift(1)
    
            normal_trial_mask = (data['condition'] == 'response') & (data['prev_condition'] == 'response')
            catch_trial_mask = (data['condition'] == 'response') & (data['prev_condition'] == 'no_response')
    
            # Reaction time filtering per observer
            mean_rt = data.groupby('observer')['rt'].transform('mean')
            std_rt = data.groupby('observer')['rt'].transform('std')
    
            valid_trial_mask = (data['rt'] > 0.2) & (data['rt'] < (mean_rt + 3.5 * std_rt))
            prev_valid_mask = valid_trial_mask.groupby(data['observer']).shift(1)
            valid_data_mask = valid_trial_mask & prev_valid_mask
    
            # Filter sets
            data_filtered_catch = data[catch_trial_mask].copy()
            data_filtered_normal = data[normal_trial_mask].copy()
    
            # Grubbs filtering and demeaning WITHIN each observer on Catch condition
            data_final_clean_catch, catch_outliers_count = filter_outliers_by_observer(data_filtered_catch, alpha=0.05)
            data_final_clean_catch['bias_toward_prev_demeaned'] = (
                data_final_clean_catch['error'] - data_final_clean_catch.groupby('observer')['error'].transform('mean')
            )
    
            # Grubbs filtering and demeaning WITHIN each observer on Normal condition
            data_final_clean_normal, normal_outliers_count = filter_outliers_by_observer(data_filtered_normal, alpha=0.05)
            data_final_clean_normal['bias_toward_prev_demeaned'] = (
                data_final_clean_normal['error'] - data_final_clean_normal.groupby('observer')['error'].transform('mean')
            )
    
            if save_output:
                data_final_clean_catch.to_csv(readout_path + 'catch.csv', index=False)
                data_final_clean_normal.to_csv(readout_path + 'normal.csv', index=False)
    
            print(f"Raw rows loaded: {len(data)}")
            print(f"Cleaned rows: {len(data_final_clean_normal) + len(data_final_clean_catch)}")
            print(f"Outlier trial rows removed via Grubbs test (catch): {catch_outliers_count}")
            print(f"Outlier trial rows removed via Grubbs test (normal): {normal_outliers_count}")
    
            return data_final_clean_catch, data_final_clean_normal

        #Filtering and processing for experiment 1 which had a similar set-up
        if experiment in (1):
            datacolumns = ['orientation', 'reported', 'rt']
            for col in datacolumns:
                data[col] = pd.to_numeric(data[col], errors='coerce')
    
            orig_error = data['orientation'] - data['reported']
            data['error'] = (orig_error + 90) % 180 - 90
    
            data['prev_orientation'] = data.groupby('observer')['orientation'].shift(1)
            data['dist_from_prev'] = (data['orientation'] - data['prev_orientation'] + 90) % 180 - 90

            # Reaction Time Filtering per observer
            mean_rt = data.groupby('observer')['rt'].transform('mean')
            std_rt = data.groupby('observer')['rt'].transform('std')
    
            valid_trial_mask = (data['rt'] > 0.2) & (data['rt'] < (mean_rt + 3.5 * std_rt))
            prev_valid_mask = valid_trial_mask.groupby(data['observer']).shift(1)
            valid_data_mask = valid_trial_mask & prev_valid_mask
    
            data_filtered = data[valid_data_mask].copy()
    
            # Grubbs trial filter
            data_final_clean, trial_outliers_count = filter_outliers_by_observer(data_filtered, alpha=0.05)
    
            # Demean error per observer
            data_final_clean['bias_toward_prev_demeaned'] = (
                data_final_clean['error'] - data_final_clean.groupby('observer')['error'].transform('mean')
            )
    
            if save_output:
                data_final_clean.to_csv(readout_path + '.csv', index=False)
    
            print(f"Raw rows loaded: {len(data)}")
            print(f"Cleaned rows remaining: {len(data_final_clean)}")
            print(f"Outlier trial rows removed via Grubbs test: {trial_outliers_count}")
    
            return data_final_clean
    @staticmethod
    def calc_running_jackknife(x, y, window_size=15.0, step=1.0, xendpoint=90):
        '''
        the running jackknife average
        '''
        x_centers = np.arange(-xendpoint + window_size, xendpoint - window_size , step)
        means=[]
        jack_se=[]
    
        for center in x_centers:
            in_window = (x >= center - window_size/2) & (x < center + window_size/2)
            y_win = y[in_window]
            n = len(y_win)
    
            if n > 2:
                mean_full = np.mean(y_win)
                jack_means = (np.sum(y_win) - y_win) / (n - 1)
                jack_var = ((n - 1) / n) * np.sum((jack_means - mean_full) ** 2)
                means.append(mean_full)
                jack_se.append(np.sqrt(jack_var))
            else:
                means.append(np.nan)
                jack_se.append(np.nan)
    
        return x_centers, np.array(means), np.array(jack_se)

    @staticmethod 
    def evaluate_array_prediction(xdata, ymean, xlim, y_pred_array, x_pred_grid):
        '''
        Evaluates rmse and R^2 for prediction arrays vs empirical array running averages of different sizes.
        y_pred_array is an numpy 1D array of predicted values.
        x_pred_grid the x-coordinates corresponding to y_pred_array. 
        xdata - x coordinates of data, ymean - running average means at those coordinates
        '''
        y_pred_array = np.asarray(y_pred_array).flatten()
        x_pred_grid = np.asarray(x_pred_grid).flatten()
    
        y_pred_aligned = np.interp(xdata, x_pred_grid, y_pred_array)
        
        #Calculate Rmse, R^2
        residuals = ymean - y_pred_aligned
        rmse = np.sqrt(np.mean(residuals ** 2))
        
        ss_res = np.sum(residuals ** 2)
        ss_tot = np.sum((ymean - np.mean(ymean)) ** 2)
        r_squared = 1 - (ss_res / ss_tot)
        return rmse, r_squared