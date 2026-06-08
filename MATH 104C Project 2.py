import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
import scipy.linalg as la

# ==========================================
# PROBLEM A: Elliptic PDE (Laplace)
# ==========================================
def solve_laplace(h, tol=1e-5, max_iter=10000, plot=False):
    N = int(1/h)
    x = np.linspace(0, 1, N+1)
    y = np.linspace(0, 1, N+1)
    X, Y = np.meshgrid(x, y)
    
    w = np.zeros((N+1, N+1))
    
    # Boundary Conditions
    w[-1, :] = 100 * x  # Top boundary (y=1)
    w[:, -1] = 100 * y  # Right boundary (x=1)
    
    # Gauss-Seidel Iteration
    for iteration in range(max_iter):
        w_old = w.copy()
        for i in range(1, N):
            for j in range(1, N):
                w[i, j] = 0.25 * (w[i+1, j] + w[i-1, j] + w[i, j+1] + w[i, j-1])
        if np.max(np.abs(w - w_old)) < tol:
            break
            
    exact = 100 * X * Y
    
    # --- PRINT TABLE (Middle Slice: y = 0.5) ---
    mid_j = N // 2
    print(f"\n[Problem A] Laplace Data Table (Slice at y = {y[mid_j]:.2f}) | h = {h}")
    print(f"{'x':<8} | {'Exact':<10} | {'Numerical':<10} | {'Abs Error':<10}")
    print("-" * 45)
    for i in range(N+1):
        print(f"{x[i]:<8.4f} | {exact[mid_j, i]:<10.4f} | {w[mid_j, i]:<10.4f} | {abs(exact[mid_j, i] - w[mid_j, i]):<10.4e}")

    # --- PLOT ---
    if plot:
        fig = plt.figure(figsize=(12, 5))
        fig.suptitle(f"Problem A: Laplace Equation (h={h})", fontweight='bold')
        
        ax1 = fig.add_subplot(121, projection='3d')
        ax1.plot_surface(X, Y, w, cmap=cm.viridis)
        ax1.set_title("Numerical Solution")
        ax1.set_xlabel('X'); ax1.set_ylabel('Y'); ax1.set_zlabel('u(x,y)')
        
        ax2 = fig.add_subplot(122, projection='3d')
        ax2.plot_surface(X, Y, np.abs(exact - w), cmap=cm.magma)
        ax2.set_title("Absolute Error")
        ax2.set_xlabel('X'); ax2.set_ylabel('Y')

# ==========================================
# PROBLEM B: Parabolic PDE (1D Heat)
# ==========================================
def solve_heat_1d(h, k, T_end, method, plot=False):
    N = int(1/h)
    M = int(T_end/k)
    x = np.linspace(0, 1, N+1)
    lam = k / h**2
    
    w = np.sin(np.pi * x)
    
    if method == "forward":
        for _ in range(M):
            w_new = np.zeros_like(w)
            for i in range(1, N):
                w_new[i] = (1 - 2*lam)*w[i] + lam*(w[i+1] + w[i-1])
            w = w_new
            
    elif method == "backward":
        main_diag = (1 + 2*lam) * np.ones(N-1)
        off_diag = -lam * np.ones(N-2)
        A = np.diag(main_diag) + np.diag(off_diag, -1) + np.diag(off_diag, 1)
        for _ in range(M):
            w[1:N] = la.solve(A, w[1:N])
            
    elif method == "crank-nicolson":
        main_diag = (1 + lam) * np.ones(N-1)
        off_diag = -lam/2 * np.ones(N-2)
        A = np.diag(main_diag) + np.diag(off_diag, -1) + np.diag(off_diag, 1)
        for _ in range(M):
            b = np.zeros(N-1)
            for i in range(1, N):
                b[i-1] = (1 - lam)*w[i] + (lam/2)*(w[i+1] + w[i-1])
            w[1:N] = la.solve(A, b)

    exact = np.exp(-np.pi**2 * T_end) * np.sin(np.pi * x)
    error = np.abs(w - exact)
    
    # --- PRINT TABLE ---
    print(f"\n[Problem B] {method.upper()} Method | k = {k}, lam = {lam:.2f} | T = {T_end}")
    print(f"{'x':<8} | {'Exact':<10} | {'Numerical':<10} | {'Abs Error':<10}")
    print("-" * 45)
    for i in range(0, N+1, max(1, N//5)): # Print ~5 points to keep it clean
        try:
            print(f"{x[i]:<8.4f} | {exact[i]:<10.4f} | {w[i]:<10.4f} | {error[i]:<10.4e}")
        except OverflowError:
            print(f"{x[i]:<8.4f} | DIVERGED")

    # --- PLOT ---
    if plot:
        plt.figure(figsize=(8, 5))
        plt.plot(x, exact, 'k-', linewidth=3, label="Exact Solution")
        safe_w = np.copy(w)
        if np.max(np.abs(safe_w)) > 10: safe_w[:] = np.nan # Hide if diverged violently
        
        plt.plot(x, safe_w, 'r--o', label=f"Numerical ({method})")
        plt.title(f"1D Heat Equation at T={T_end} ({method.upper()}) | $\\lambda={lam:.2f}$")
        plt.xlabel("Position (x)")
        plt.ylabel("Temperature u(x,t)")
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.6)

# ==========================================
# PROBLEM C1: Poisson with Source Term
# ==========================================
def solve_poisson(h, tol=1e-5, plot=False):
    N = int(1/h)
    x = np.linspace(0, 1, N+1)
    y = np.linspace(0, 1, N+1)
    X, Y = np.meshgrid(x, y)
    
    w = np.zeros((N+1, N+1))
    f = -2 * np.pi**2 * np.sin(np.pi * X) * np.sin(np.pi * Y)
    
    for iteration in range(5000):
        w_old = w.copy()
        for i in range(1, N):
            for j in range(1, N):
                w[i, j] = 0.25 * (w[i+1, j] + w[i-1, j] + w[i, j+1] + w[i, j-1] - h**2 * f[i,j])
        if np.max(np.abs(w - w_old)) < tol:
            break
            
    exact = np.sin(np.pi * X) * np.sin(np.pi * Y)
    
    # --- PRINT TABLE (Middle Slice) ---
    mid_j = N // 2
    print(f"\n[Problem C1] Poisson Data Table (Slice at y = {y[mid_j]:.2f}) | h = {h}")
    print(f"{'x':<8} | {'Exact':<10} | {'Numerical':<10} | {'Abs Error':<10}")
    print("-" * 45)
    for i in range(N+1):
        print(f"{x[i]:<8.4f} | {exact[mid_j, i]:<10.4f} | {w[mid_j, i]:<10.4f} | {abs(exact[mid_j, i] - w[mid_j, i]):<10.4e}")

    # --- PLOT ---
    if plot:
        fig = plt.figure(figsize=(6, 5))
        ax = fig.add_subplot(111, projection='3d')
        ax.plot_surface(X, Y, w, cmap='plasma')
        ax.set_title(f"Problem C1: Poisson Equation (h={h})")
        ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('u(x,y)')

# ==========================================
# PROBLEM C2: 2D Heat Equation Stability
# ==========================================
def solve_heat_2d_explicit(h, k, T_end, plot=False):
    N = int(1/h)
    M = int(T_end/k)
    x = np.linspace(0, 1, N+1)
    y = np.linspace(0, 1, N+1)
    X, Y = np.meshgrid(x, y)
    lam = k / h**2
    
    w = np.sin(np.pi * X) * np.sin(np.pi * Y)
    
    for _ in range(M):
        w_new = np.zeros_like(w)
        for i in range(1, N):
            for j in range(1, N):
                w_new[i,j] = (1 - 4*lam)*w[i,j] + lam*(w[i+1,j] + w[i-1,j] + w[i,j+1] + w[i,j-1])
        w = w_new.copy()
        
    exact = np.exp(-2 * np.pi**2 * T_end) * np.sin(np.pi * X) * np.sin(np.pi * Y)
    error = np.abs(w - exact)
    max_error = np.max(error)
    status = "STABLE" if max_error < 10 else "DIVERGED"
    
    # --- PRINT TABLE (Middle Slice) ---
    mid_j = N // 2
    print(f"\n[Problem C2] 2D Heat (Slice at y = {y[mid_j]:.2f}) | k = {k}, lam = {lam:.3f} | {status}")
    print(f"{'x':<8} | {'Exact':<10} | {'Numerical':<10} | {'Abs Error':<10}")
    print("-" * 45)
    for i in range(0, N+1, max(1, N//5)):
        try:
            print(f"{x[i]:<8.4f} | {exact[mid_j, i]:<10.4f} | {w[mid_j, i]:<10.4f} | {error[mid_j, i]:<10.4e}")
        except OverflowError:
            print(f"{x[i]:<8.4f} | DIVERGED")

    # --- PLOT ---
    if plot and status == "STABLE":
        fig = plt.figure(figsize=(6, 5))
        ax = fig.add_subplot(111, projection='3d')
        ax.plot_surface(X, Y, w, cmap='inferno')
        ax.set_title(f"Problem C2: 2D Heat (k={k}, $\\lambda={lam:.2f}$)")
        ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Temperature')

# ==========================================
# EXECUTION SCRIPT
# ==========================================
if __name__ == "__main__":
    
    print("\n" + "="*50 + "\nPROBLEM A: LAPLACE\n" + "="*50)
    solve_laplace(h=1/4)
    solve_laplace(h=1/8)
    solve_laplace(h=1/16, plot=True) # Plot the finest mesh
        
    print("\n" + "="*50 + "\nPROBLEM B: 1D HEAT\n" + "="*50)
    h_b = 0.1
    T_end = 0.1
    solve_heat_1d(h_b, 0.004, T_end, "forward", plot=True)       # Stable
    solve_heat_1d(h_b, 0.006, T_end, "forward", plot=True)       # Unstable (Will break graph on purpose)
    solve_heat_1d(h_b, 0.006, T_end, "crank-nicolson", plot=True)# Stable implicit

    print("\n" + "="*50 + "\nPROBLEM C1: POISSON\n" + "="*50)
    solve_poisson(h=1/4)
    solve_poisson(h=1/8)
    solve_poisson(h=1/16, plot=True) # Plot the finest mesh
    
    print("\n" + "="*50 + "\nPROBLEM C2: 2D HEAT STABILITY\n" + "="*50)
    h_c2 = 0.1
    T_end2 = 0.05
    # The stability condition for 2D explicit is lambda <= 0.25 (not 0.5 like in 1D)
    solve_heat_2d_explicit(h_c2, 0.0020, T_end2, plot=True)  # Stable (lam = 0.2 < 0.25)
    solve_heat_2d_explicit(h_c2, 0.0030, T_end2, plot=True)  # Unstable (lam = 0.3 > 0.25)
    
    # Show all generated graphs
    plt.show()