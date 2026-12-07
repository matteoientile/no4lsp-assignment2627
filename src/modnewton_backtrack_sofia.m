function [xk, fk, gradfk_norm, k, xseq, btseq] = modnewton_backtrack_sofia(x0, f, gradf, Hessf, kmax, tolgrad, c1, rho, btmax, bkmax, beta)
% Modified Newton method with Armijo Backtracking
% Hessian correction to ensure a positive definite Newton system

if nargin < 11 || isempty(beta)
    beta = 1e-3;  % default threshold for the Hessian correction
end

k = 0;  % number of completed iterations
xk = x0(:);  % initial point as a column vector
n = numel(xk);  % problem dimension
alpha0 = 1;  % initial step length for Newton's method

fk = f(xk);  % initial function value
gradfk = gradf(xk);  % initial gradient
gradfk_norm = norm(gradfk);  % gradient norm for the stopping criterion

save_path = (n <= 1000);  % avoid storing full trajectories for large dimensions
if save_path
    xseq = zeros(n, kmax);  % preallocate the sequence of accepted iterates
else
    xseq = [];  % no trajectory storage for n = 100000
end
btseq = zeros(1, kmax);  % backtracking reductions at each iteration

while gradfk_norm > tolgrad && k < kmax

    Hk = Hessf(xk);  % Hessian at the current iterate
    diagH = full(diag(Hk));  % diagonal entries of the Hessian
    min_diag = min(diagH);  % smallest diagonal entry of the Hessian

    if min_diag > 0
        tauk = 0;  % no initial shift if all diagonal entries are positive
    else
        tauk = -min_diag + beta;  % initial spectral shift to make the diagonal positive
    end

    if isdiag(Hk)  % diagonal Hessian in our assigned problem
        pk = -gradfk ./ (diagH + tauk);  % modified Newton direction, computed component-wise
    else
        cholesky_satisfied = false;  % Cholesky is needed for a general Hessian

        for jshift = 1:bkmax
            Bk = Hk + tauk * speye(n);  % modified Hessian Bk = Hk + tauk*I
            [R, chol_flag] = chol(Bk);  % check positive definiteness through Cholesky

            if chol_flag == 0
                pk = -(R \ (R' \ gradfk));  % solve Bk*pk = -gradfk using R'*R
                cholesky_satisfied = true;
                break
            end

            tauk = max(2 * tauk, beta);  % increase the shift if Cholesky fails
        end

        if ~cholesky_satisfied
            fprintf('Modified Newton stopped at iteration %d: Cholesky failed\n', k);
            break
        end
    end

    gradfk_pk = gradfk' * pk;  % directional derivative, negative for descent
    alphak = alpha0;  % first attempt: full Newton step
    j = 0;  % number of backtracking reductions
    armijo_satisfied = false;  % flag to track the Armijo condition

    while j <= btmax && alphak > 1e-12  % stop if btmax is reached or step is too small
        fk_new = f(xk + alphak * pk);  % objective at the trial iterate

        if fk_new <= fk + c1 * alphak * gradfk_pk  % Armijo sufficient decrease
            armijo_satisfied = true;
            break
        end

        if j == btmax  % avoid an extra reduction after the last allowed trial
            break
        end

        alphak = rho * alphak;  % reduce the step length
        j = j + 1;  % count the reduction
    end

    if ~armijo_satisfied
        fprintf('Backtracking stopped at iteration %d\n', k);
        fprintf('alpha = %.3e, reductions = %d, gTp = %.3e\n', ...
            alphak, j, gradfk_pk);
        break  % stop if no acceptable step is found
    end

    xk = xk + alphak * pk;  % update the iterate
    fk = fk_new;  % function value already computed during line search
    gradfk = gradf(xk);  % gradient at the new iterate
    gradfk_norm = norm(gradfk);  % update the stopping criterion
    k = k + 1;  % count the accepted iteration

    if save_path
        xseq(:, k) = xk;  % store the accepted iterate
    end
    btseq(k) = j;  % store the corresponding backtracking reductions
end

if save_path
    xseq = xseq(:, 1:k);  % discard unused trajectory columns
end
btseq = btseq(1:k);  % discard unused backtracking entries

end