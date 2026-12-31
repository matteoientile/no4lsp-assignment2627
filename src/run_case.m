function [r, xk, path] = run_case(problem, x0, method, hg, hh)
% Use the parameters from Point 3 for one experiment
% A missing FD step is represented by NaN

n = numel(x0);
t = find([2 1000 100000] == n);
assert(~isempty(t), 'Unexpected dimension')
c1 = 1e-4;
rho = 0.5;
tol = 1e-6;
beta = 1e-3;
hgName = "exact";
hhName = "exact";

if problem == "Diagonal"
    f = @(x) f_diag(x, 4);
    g = @(x) gradf_diag(x, 4);
    H = @(x) hessf_diag(x, 4);
    gFD = @(x) gradf_diag_fd(x, 4, hg);
    HFD = @(x) hessf_diag_fd(x, 4, hh);
    type = "FR";
    btmax = 50;
    if n == 2
        beta = 1;
    end
else
    assert(problem == "Non-diagonal")
    f = @f_nondiag;
    g = @gradf_nondiag;
    H = @hessf_nondiag;
    gFD = @(x) gradf_nondiag_fd(x, hg);
    if isnan(hg)
        HFD = @(x) hessf_nondiag_fd(x, hh, g);
    else
        HFD = @(x) hessf_nondiag_fd(x, hh);
    end
    type = "PR";
    btmax = 35;
end

% Keep the exact gradient available for an independent final check
gradf = g;
if ~isnan(hg)
    gradf = gFD;
    hgName = "FD";
end

if method == "NCG"
    assert(isnan(hh), 'NCG does not use a Hessian')
    hhName = "unused";
    name = "NCG-" + type;
    limits = [500 5000 10000];
    kmax = limits(t);
    if type == "FR"
        tolerances = [1e-6 2e-5 1e-2];
        tol = tolerances(t);
    end
    timer = tic;
    [xk,fk,gn,k,X,bt,q,note,flag] = ncg_backtrack( ...
        x0,f,gradf,kmax,tol,c1,rho,btmax,type,1);
else
    assert(method == "Modified Newton")
    name = method;
    kmax = 100;
    if ~isnan(hh)
        H = HFD;
        hhName = "FD";
    end
    timer = tic;
    [xk,fk,gn,k,X,bt,q,note,flag] = modnewton_backtrack( ...
        x0,f,gradf,H,kmax,tol,c1,rho,btmax,50,beta);
end
seconds = toc(timer);

% Distinguish the solver stopping criterion from exact stationarity
exactNorm = norm(g(xk));
ok = isfinite(fk) && gn <= tol && flag == "Gradient tolerance satisfied";
r = struct('Problem',problem,'Method',name,'n',n, ...
    'Gradient',hgName,'Hessian',hhName,'hGrad',hg,'hHess',hh, ...
    'Tolgrad',tol,'Kmax',kmax,'F',fk,'GradNorm',gn, ...
    'ExactGradNorm',exactNorm,'Iterations',k,'Backtracks',sum(bt), ...
    'Q',q,'Seconds',seconds,'Converged',ok, ...
    'BothChecks',ok && exactNorm <= tol,'Flag',flag,'QNote',note);

path = [];
if n == 2
    assert(isequal(size(X),[2 k]))
    path = [x0, X];
end
end
