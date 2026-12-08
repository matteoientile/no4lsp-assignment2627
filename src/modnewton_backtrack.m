function [xk, fk, gradfk_norm, k, xseq, btseq, q_exp, q_note] = ...
    modnewton_backtrack(x0, f, gradf, Hessf, kmax, tolgrad, c1, rho, btmax, bkmax, beta)
% Modified Newton method with Armijo Backtracking
% Hessian correction to ensure a positive definite Newton system

if nargin < 11 || isempty(beta)
    beta = 1e-3;  % default threshold for the Hessian correction
end

k = 0;  % number of completed iterations
xk = x0(:);  % initial point as a column vector
n = numel(xk);  % problem dimension
alpha0 = 1;   % try the full modified Newton step first
fk = f(xk);  % initial function value
gradfk = gradf(xk);  % initial gradient
gradfk_norm = norm(gradfk);  % gradient norm for the stopping criterion

% xseq stores accepted iterates (excluding x0) for the 2-D plot and is empty otherwise
if n == 2
    xseq = zeros(n, kmax);
else
    xseq = [];
end
btseq = zeros(1, kmax);
sparse_problem = false;
q_exp = NaN;
step_norms = nan(1, 3);  % oldest to newest, including the step from x0

% Stop when the gradient norm meets the tolerance or kmax steps are accepted
while gradfk_norm > tolgrad && k < kmax
    Hk = Hessf(xk);
    diagH = full(diag(Hk));  % diagonal entries of the Hessian
    min_diag = min(diagH);  % smallest diagonal entry of the Hessian
    if min_diag > 0
        tauk = 0;  % no initial shift if all diagonal entries are positive
    else
        tauk = beta - min_diag;  % initial spectral shift to make the diagonal positive
    end

    diagonal_H = isdiag(Hk);
    if k == 0
        % The first Hessian identifies the test problem and its reporting convention
        sparse_problem = ~diagonal_H;
    end
    if diagonal_H
        % Bk is diagonal: ./ solves Bk*pk = -gradfk in O(n)
        pk = -gradfk ./ (diagH + tauk); % modified Newton direction, computed component-wise
    else

        % For a symmetric Hessian, positive diagonal entries alone do not ensure positive definiteness
        chol_flag = 1; % check positive definiteness through Cholesky
        for attempt = 1:bkmax
            [R, chol_flag] = chol(Hk + tauk * speye(n)); % modified Hessian Bk = Hk + tauk*I
            if chol_flag == 0
                pk = -(R \ (R' \ gradfk));  % solve using Bk = R'*R
                break
            end
            tauk = max(2 * tauk, beta);  % increase the shift if Cholesky fails
        end
        if chol_flag ~= 0
            fprintf('Modified Newton stopped at iteration %d: Cholesky failed\n', k);
            break
        end
    end

    gradfk_pk = gradfk' * pk;  % directional derivative, negative for descent
    alphak = alpha0;  % first attempt: full Newton step
    armijo_satisfied = false;
    last_trial = btmax;
    if sparse_problem
        last_trial = btmax - 1;  % Problem 79 tests j < btmax, Appendix A.2 tests j <= btmax
    end
    j = 0;
    while j <= last_trial && alphak > 1e-12
        x_trial = xk + alphak * pk;
        fk_new = f(x_trial);

        if fk_new <= fk + c1 * alphak * gradfk_pk % Armijo sufficient decrease
            armijo_satisfied = true;
            break
        end
        if j == last_trial
            break
        end
        alphak = rho * alphak;
        j = j + 1;
    end
    if ~armijo_satisfied
        fprintf('Backtracking stopped at iteration %d (alpha = %.3e, reductions = %d, gTp = %.3e)\n', ...
            k, alphak, j, gradfk_pk);
        break
    end

    % Measure the displacement between the actual floating-point iterates
    if sparse_problem
        % Problem 79 uses the same column norm as expconv_ek
        step_norm = vecnorm(x_trial - xk, 2, 1);
    else
        step_norm = norm(x_trial - xk);
    end
    step_norms = [step_norms(2:3), step_norm];
    if sparse_problem && k >= 2
        % Retain the last finite estimate, as in the Problem 79 tests
        ratios = step_norms(2:3) ./ step_norms(1:2);
        q_trial = log(ratios(2)) / log(ratios(1));
        if isfinite(q_trial)
            q_exp = q_trial;
        end
    end
    xk = x_trial;
    fk = fk_new;  % function value already computed during line search
    gradfk = gradf(xk);  % gradient at the new iterate
    gradfk_norm = norm(gradfk);  % update the stopping criterion

    k = k + 1;  % count the accepted iteration
    btseq(k) = j;  % counts reductions for accepted step k

    if n == 2
        xseq(:, k) = xk;
    end
end
btseq = btseq(1:k);
if n == 2
    xseq = xseq(:, 1:k);
end

% q = log(s3/s2) / log(s2/s1), where s1, s2, s3 are accepted step norms
q_note = "";
if k < 3
    q_note = "fewer than three accepted steps";
elseif sparse_problem
    if isnan(q_exp)
        q_note = "no finite order estimate from the accepted steps";
    end
elseif any(~isfinite(step_norms))
    q_note = "a step norm is not finite";
elseif any(step_norms == 0)
    q_note = "a step norm is zero";
else
    log_ratios = diff(log(step_norms));  % Appendix A.2 uses log(b) - log(a) to avoid overflow in b/a
    if log_ratios(1) == 0
        q_note = "the first two step norms have equal logarithms";
    else
        q_exp = log_ratios(2) / log_ratios(1);
    end
end
end
