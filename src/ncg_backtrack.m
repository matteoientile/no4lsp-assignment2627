function [xk, fk, gradfk_norm, k, xseq, btseq, q_exp, q_note, flag] = ...
    ncg_backtrack(x0, f, gradf, kmax, tolgrad, c1, rho, btmax, type, alpha0)
% Nonlinear Conjugate Gradient with Armijo backtracking
% Project choice: PR for Point 1 and FR for Point 2

% Input check
if type ~= "FR" && type ~= "PR"
    error('Choose type = "FR" or type = "PR"')
end

% Initialization
xk = x0(:);  % starting point as a column vector
n = length(xk);  % number of variables
fk = f(xk);
gradfk = gradf(xk);
gradfk_norm = norm(gradfk);
pk = -gradfk;
k = 0;
flag = "Maximum number of iterations reached";

% Trajectory storage (Point 6)
xseq = [];  % empty unless the problem is two-dimensional

if n == 2  % save accepted iterates only for n = 2, excluding x0
    xseq = zeros(n, kmax);  % column j will contain x^(j)
end

btseq = zeros(1, kmax);  % backtracking reductions at each iteration
stepseq = zeros(1, kmax);  % step norms for the convergence estimate

% Outer iteration - Nonlinear Conjugate Gradient
while gradfk_norm > tolgrad && k < kmax

    % Check whether the current direction is a descent direction
    % Armijo backtracking alone does not guarantee this property
    % If necessary, discard the previous direction by setting beta_k to zero
    % Reference: Nocedal and Wright, Section 5.2, on descent and restarts

    gradfk_pk = gradfk' * pk;

    if gradfk_pk >= 0
        pk = -gradfk;  % restart with the steepest descent direction
        gradfk_pk = gradfk' * pk;  % update the slope for Armijo
    end

    % Initial trial point
    alphak = alpha0;
    bt = 0;  % no backtracking reductions yet
    xnew = xk + alphak * pk;
    fnew = f(xnew);

    % Check the Armijo condition
    if fnew <= fk + c1 * alphak * gradfk_pk
        armijo_satisfied = true;
    else
        armijo_satisfied = false;
    end

    % Backtracking
    while armijo_satisfied == false && bt < btmax
        alphak = rho * alphak;  % shorten the step without changing the direction
        bt = bt + 1;
        xnew = xk + alphak * pk;
        fnew = f(xnew);

        % Check Armijo at the new trial point
        if fnew <= fk + c1 * alphak * gradfk_pk
            armijo_satisfied = true;
        else
            armijo_satisfied = false;
        end
    end

    % Stop if backtracking did not find an acceptable step
    if armijo_satisfied == false
        flag = "Stopped because backtracking did not satisfy Armijo";
        break
    end

    % Check for stagnation before accepting the new point
    step_norm = norm(xnew - xk);
    if step_norm == 0
        flag = "Stopped because the iterate did not change";
        break
    end

    % Accept the new point and update the gradient
    gradfk_old = gradfk;
    xk = xnew;
    fk = fnew;
    gradfk = gradf(xk);
    gradfk_norm = norm(gradfk);
    denominator = gradfk_old' * gradfk_old;

    % Compute the coefficient of the previous direction
    if type == "FR"  % point 2: diagonal function
        betak = (gradfk' * gradfk) / denominator;
    else  % point 1: non-diagonal function
        betak = (gradfk' * (gradfk - gradfk_old)) / denominator;
    end
    pk = -gradfk + betak * pk;

    % Store data for the accepted iteration
    k = k + 1;
    btseq(k) = bt;  % number of backtracking reductions
    stepseq(k) = step_norm;

    % Store the trajectory (Point 6)
    if n == 2
        xseq(:, k) = xk;  % column k contains the accepted iterate
    end
end

% Remove the preallocated entries that have not been used
btseq = btseq(1:k);  % keep one entry for each accepted step
if n == 2
    xseq = xseq(:, 1:k);  % keep only the accepted points
end

% Final stopping status
if gradfk_norm <= tolgrad
    flag = "Gradient tolerance satisfied";
end

% Rate of convergence from the accepted step norms
[q_exp, q_note] = rate_of_convergence(stepseq(1:k));

if gradfk_norm > tolgrad && isfinite(q_exp)
    q_note = "Estimate from a run that did not reach the gradient tolerance";
end
end