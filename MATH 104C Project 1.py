import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 1. Problem Definitions (A, B, and C)
# ==========================================

# --- Problem A (Baseline / Well-Posed) ---
def fA(t, y): return y - t**2 + 1
def dfA_dt(t, y): return y - t**2 - 2*t + 1
def exactA(t): return (t + 1)**2 - 0.5 * np.exp(t)
def am2_algebraicA(t, i, wi, w_prev, h):
    # Algebraic isolation for y' = y - t^2 + 1
    f_i = wi - t[i]**2 + 1
    f_prev = w_prev - t[i-1]**2 + 1
    return (wi + (h / 12) * (5 * (1 - t[i+1]**2) + 8 * f_i - f_prev)) / (1 - 5 * h / 12)

# --- Problem B (Exponential Growth) ---
def fB(t, y): return 2 * y
def dfB_dt(t, y): return 4 * y
def exactB(t): return np.exp(2 * t)
def am2_algebraicB(t, i, wi, w_prev, h):
    # Algebraic isolation for y' = 2y (t and i are unused but accepted for consistency)
    return ((1 + 4*h/3) * wi - (h/6) * w_prev) / (1 - 5*h/6)

# --- Problem C (Stiffness / Rapid Decay) ---
def fC(t, y): return -15 * y
def dfC_dt(t, y): return 225 * y
def exactC(t): return np.exp(-15 * t)
def am2_algebraicC(t, i, wi, w_prev, h):
    # Algebraic isolation for y' = -15y
    return ((1 - 10*h) * wi + 1.25*h * w_prev) / (1 + 6.25*h)

# ==========================================
# 2. Generalized Numerical Methods
# ==========================================
def euler(t, h, y0, f):
    w = np.zeros(len(t))
    w[0] = y0
    for i in range(len(t) - 1): w[i+1] = w[i] + h * f(t[i], w[i])
    return w

def taylor2(t, h, y0, f, df):
    w = np.zeros(len(t))
    w[0] = y0
    for i in range(len(t) - 1): w[i+1] = w[i] + h * f(t[i], w[i]) + (h**2 / 2) * df(t[i], w[i])
    return w

def midpoint(t, h, y0, f):
    w = np.zeros(len(t))
    w[0] = y0
    for i in range(len(t) - 1): w[i+1] = w[i] + h * f(t[i] + h/2, w[i] + (h/2) * f(t[i], w[i]))
    return w

def heun(t, h, y0, f):
    w = np.zeros(len(t))
    w[0] = y0
    for i in range(len(t) - 1):
        k1 = f(t[i], w[i])
        k2 = f(t[i+1], w[i] + h * k1)
        w[i+1] = w[i] + (h / 2) * (k1 + k2)
    return w

def rk4(t, h, y0, f):
    w = np.zeros(len(t))
    w[0] = y0
    for i in range(len(t) - 1):
        k1 = f(t[i], w[i])
        k2 = f(t[i] + h/2, w[i] + h/2 * k1)
        k3 = f(t[i] + h/2, w[i] + h/2 * k2)
        k4 = f(t[i+1], w[i] + h * k3)
        w[i+1] = w[i] + (h / 6) * (k1 + 2*k2 + 2*k3 + k4)
    return w

def adams_bashforth2(t, h, w_init, f):
    w = np.zeros(len(t))
    w[0], w[1] = w_init[0], w_init[1]
    for i in range(1, len(t) - 1): w[i+1] = w[i] + (h / 2) * (3 * f(t[i], w[i]) - f(t[i-1], w[i-1]))
    return w

def adams_moulton2(t, h, w_init, am2_alg):
    w = np.zeros(len(t))
    w[0], w[1] = w_init[0], w_init[1]
    for i in range(1, len(t) - 1): 
        # Pass t and i to handle non-autonomous equations like Problem A
        w[i+1] = am2_alg(t, i, w[i], w[i-1], h)
    return w

def predictor_corrector(t, h, w_init, f):
    w = np.zeros(len(t))
    w[0], w[1] = w_init[0], w_init[1]
    for i in range(1, len(t) - 1):
        w_pred = w[i] + (h / 2) * (3 * f(t[i], w[i]) - f(t[i-1], w[i-1]))
        w[i+1] = w[i] + (h / 12) * (5 * f(t[i+1], w_pred) + 8 * f(t[i], w[i]) - f(t[i-1], w[i-1]))
    return w

# ==========================================
# 3. Main Execution Engine
# ==========================================
plt.rcParams.update({'font.size': 10})
step_sizes = [0.2, 0.1, 0.05]

# Master list of all problems to iterate through
problems = [
    {"name": "Problem A (Well-Posed)", "f": fA, "df": dfA_dt, "exact": exactA, "am2": am2_algebraicA, "y0": 0.5, "t0": 0.0, "tf": 2.0},
    {"name": "Problem B (Growth)", "f": fB, "df": dfB_dt, "exact": exactB, "am2": am2_algebraicB, "y0": 1.0, "t0": 0.0, "tf": 2.0},
    {"name": "Problem C (Stiffness)", "f": fC, "df": dfC_dt, "exact": exactC, "am2": am2_algebraicC, "y0": 1.0, "t0": 0.0, "tf": 2.0}
]

# Formatting dictionary for 8 distinct lines per graph
plot_styles = {
    "Euler":      {'fmt': 'r--o', 'alpha': 0.7, 'ms': 4},
    "Taylor2":    {'fmt': 'y--x', 'alpha': 0.7, 'ms': 4},
    "Midpoint":   {'fmt': 'c--v', 'alpha': 0.7, 'ms': 4},
    "Heun":       {'fmt': 'g-.s', 'alpha': 0.7, 'ms': 4},
    "RK4":        {'fmt': 'b-^',  'alpha': 0.9, 'ms': 5},
    "AB2":        {'fmt': 'k:p',  'alpha': 0.7, 'ms': 4},
    "AM2":        {'fmt': 'm--d', 'alpha': 0.9, 'ms': 4},
    "Pred-Corr":  {'fmt': 'tab:orange', 'linestyle': '-.', 'marker': '*', 'alpha': 0.9, 'ms': 5}
}

for prob in problems:
    print(f"\n\n{'#'*120}")
    print(f"STARTING ANALYSIS: {prob['name']}")
    print(f"{'#'*120}")
    
    for h in step_sizes:
        t = np.arange(prob['t0'], prob['tf'] + h/2, h) 
        exact = prob['exact'](t)
        
        # Compute Methods
        sol_euler = euler(t, h, prob['y0'], prob['f'])
        sol_taylor = taylor2(t, h, prob['y0'], prob['f'], prob['df'])
        sol_midpoint = midpoint(t, h, prob['y0'], prob['f'])
        sol_heun = heun(t, h, prob['y0'], prob['f'])
        sol_rk4 = rk4(t, h, prob['y0'], prob['f'])
        sol_ab2 = adams_bashforth2(t, h, sol_rk4, prob['f']) 
        sol_am2 = adams_moulton2(t, h, sol_rk4, prob['am2'])
        sol_pc = predictor_corrector(t, h, sol_rk4, prob['f'])

        # Store in dict for plotting and easier iteration
        methods = {
            "Euler": sol_euler,
            "Taylor2": sol_taylor,
            "Midpoint": sol_midpoint,
            "Heun": sol_heun,
            "RK4": sol_rk4,
            "AB2": sol_ab2,
            "AM2": sol_am2,
            "Pred-Corr": sol_pc
        }

        # --- TERMINAL TABLES ---
        print(f"\n{'='*115}")
        print(f"{prob['name']} | RESULTS FOR h = {h}")
        print(f"{'='*115}")
        
        print(f"\nTABLE 1: Single-Step Methods")
        header1 = (f"{'t':<6} | {'Exact':<9} | {'Euler':<9} | {'Euler Err':<9} | "
                   f"{'Taylor2':<9} | {'Tay2 Err':<9} | {'Midpt':<9} | {'Midpt Err':<9} | "
                   f"{'Heun':<9} | {'Heun Err':<9}")
        print(header1)
        print("-" * len(header1))

        for i in range(len(t)):
            try:
                row1 = (f"{t[i]:<6.2f} | {exact[i]:<9.4f} | {sol_euler[i]:<9.4f} | {abs(exact[i] - sol_euler[i]):<9.4f} | "
                        f"{sol_taylor[i]:<9.4f} | {abs(exact[i] - sol_taylor[i]):<9.4f} | {sol_midpoint[i]:<9.4f} | {abs(exact[i] - sol_midpoint[i]):<9.4f} | "
                        f"{sol_heun[i]:<9.4f} | {abs(exact[i] - sol_heun[i]):<9.4f}")
                print(row1)
            except OverflowError:
                print(f"{t[i]:<6.2f} | DIVERGED (Value too large to print)")

        print(f"\nTABLE 2: RK4 and Multistep Methods")
        header2 = (f"{'t':<6} | {'Exact':<9} | {'RK4':<9} | {'RK4 Err':<9} | "
                   f"{'AB2':<9} | {'AB2 Err':<9} | {'AM2':<9} | {'AM2 Err':<9} | "
                   f"{'PC':<9} | {'PC Err':<9}")
        print(header2)
        print("-" * len(header2))
            
        for i in range(len(t)):
            try:
                row2 = (f"{t[i]:<6.2f} | {exact[i]:<9.4f} | {sol_rk4[i]:<9.4f} | {abs(exact[i] - sol_rk4[i]):<9.4f} | "
                        f"{sol_ab2[i]:<9.4f} | {abs(exact[i] - sol_ab2[i]):<9.4f} | {sol_am2[i]:<9.4f} | {abs(exact[i] - sol_am2[i]):<9.4f} | "
                        f"{sol_pc[i]:<9.4f} | {abs(exact[i] - sol_pc[i]):<9.4f}")
                print(row2)
            except OverflowError:
                print(f"{t[i]:<6.2f} | DIVERGED (Value too large to print)")

        # --- GENERATE PLOTS ---
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        fig.suptitle(f"{prob['name']} | Step Size h = {h}", fontsize=16, fontweight='bold')
        
        ax1.plot(t, exact, 'k-', linewidth=4, label='Exact Solution', alpha=0.5)
        
        # Plot 1: Solutions
        for name, sol in methods.items():
            # Cap extremely divergent values so they don't break the Y-axis scale
            safe_sol = np.copy(sol)
            if np.max(np.abs(safe_sol)) > 1e4: 
                safe_sol[:] = np.nan
            
            style = plot_styles[name]
            if 'linestyle' in style:
                ax1.plot(t, safe_sol, color=style['fmt'], linestyle=style['linestyle'], marker=style['marker'], 
                         alpha=style['alpha'], markersize=style['ms'], label=name)
            else:
                ax1.plot(t, safe_sol, style['fmt'], alpha=style['alpha'], markersize=style['ms'], label=name)
                
        ax1.set_title("Numerical Approximations vs Exact")
        ax1.set_xlabel("Time (t)")
        ax1.set_ylabel("y(t)")
        ax1.legend(loc='best', fontsize=8)
        ax1.grid(True, linestyle='--', alpha=0.7)
        
        # Plot 2: Absolute Errors
        for name, sol in methods.items():
            error = np.abs(exact - sol)
            error[0] = np.nan # Hide the 0 error at t=0 for the log scale plot
            style = plot_styles[name]
            
            if 'linestyle' in style:
                ax2.plot(t, error, color=style['fmt'], linestyle=style['linestyle'], marker=style['marker'], 
                         alpha=style['alpha'], markersize=style['ms'], label=name)
            else:
                ax2.plot(t, error, style['fmt'], alpha=style['alpha'], markersize=style['ms'], label=name)
            
        ax2.set_title("Absolute Error (Log Scale)")
        ax2.set_xlabel("Time (t)")
        ax2.set_ylabel("Error")
        ax2.set_yscale('log')
        ax2.legend(loc='upper left', bbox_to_anchor=(1, 1), fontsize=9)
        ax2.grid(True, which="both", linestyle='--', alpha=0.5)
        
        plt.tight_layout(rect=[0, 0, 0.85, 1])

# Halt execution and show all 9 plots at the very end
plt.show()