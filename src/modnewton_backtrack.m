function [xk, fk, gradfk_norm, k, xseq, btseq, q_exp, q_note, flag] = ...
    modnewton_backtrack(x0, f, gradf, Hessf, kmax, tolgrad, c1, rho, btmax, bkmax, beta)
% Modified Newton method with Armijo backtracking
% Hessian correction Bk = Hk + tauk * I

% Input check
if beta <= 0
    error('Choose beta > 0')
end

% Initialization
xk = x0(:);  % starting point as a column vector
n = length(xk);  % number of variables
fk = f(xk);
gradfk = gradf(xk);
gradfk_norm = norm(gradfk);
alpha0 = 1;  % try the full modified Newton step first
identity = speye(n);  % sparse identity for the Hessian correction
k = 0;
flag = "Maximum number of iterations reached";

% Trajectory storage (Point 6)
xseq = [];  % empty unless the problem is two-dimensional

if n == 2  % save accepted iterates only for n = 2, excluding x0
    xseq = zeros(n, kmax);  % column j will contain x^(j)
end

btseq = zeros(1, kmax);  % backtracking reductions at each iteration
stepseq = zeros(1, kmax);  % step norms for the convergence estimate

% Outer iteration - Modified Newton
while gradfk_norm > tolgrad && k < kmax

    % Evaluate the Hessian and extract its diagonal
    Hk = Hessf(xk);
    diagH = full(diag(Hk));  % store only the diagonal entries as a full vector
    min_diag = min(diagH);

    % Initial shift based on the diagonal entries
    if min_diag > 0
        tauk = 0;
    else
        tauk = beta - min_diag;
    end

    % Compute the modified Newton direction
    if isdiag(Hk)

        % Diagonal Hessian (Point 2)
        pk = -gradfk ./ (diagH + tauk);  % solve the diagonal system component-wise

    else

        % Non-diagonal Hessian (Point 1)
        bk = 0;  % number of Cholesky attempts
        cholesky_satisfied = false;  % no successful factorization yet

        % Try different corrections until Cholesky succeeds
        while cholesky_satisfied == false && bk < bkmax

            % Build the corrected Hessian with the current shift
            Bk = Hk + tauk * identity;

            % Attempt the Cholesky factorization
            [R, chol_flag] = chol(Bk);
            bk = bk + 1;

            % A zero flag means that the factorization succeeded
            if chol_flag == 0
                cholesky_satisfied = true;  % the factors satisfy Bk = R' * R
            else
                cholesky_satisfied = false;

                % Increase the shift only if another attempt is available
                if bk < bkmax
                    tauk = max(2 * tauk, beta);
                end
            end
        end

        % Stop if no acceptable correction was found
        if cholesky_satisfied == false
            flag = "Stopped because the Hessian correction failed";
            break  % stop the outer Modified Newton iteration
        end

        % Solve Bk * pk = -gradfk using the Cholesky factors
        y = R' \ (-gradfk);  % solve the lower triangular system
        pk = R \ y;  % solve the upper triangular system
    end

    % Check that the current direction is a descent direction
    gradfk_pk = gradfk' * pk;
    if gradfk_pk >= 0
        flag = "Stopped because the direction is not a descent direction";
        break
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
    xk = xnew;
    fk = fnew;
    gradfk = gradf(xk);
    gradfk_norm = norm(gradfk);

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

% Experimental order from the last three accepted step norms
[q_exp, q_note] = rate_of_convergence(stepseq(1:k));

if gradfk_norm > tolgrad && isfinite(q_exp)
    q_note = "Estimate from a run that did not reach the gradient tolerance";
end
end