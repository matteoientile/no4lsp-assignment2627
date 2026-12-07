function [xk, fk, gradfk_norm, k, xseq, btseq] = ncg_backtrack_sofia(x0, f, gradf, kmax, tolgrad, c1, rho, btmax, type, alpha0)
% Nonlinear Conjugate Gradient with Armijo Backtracking
% type = "FR" uses Fletcher-Reeves, while type = "PR" uses Polak-Ribiere

if nargin < 10 || isempty(alpha0)  % use alpha0 = 1 if not specified
    alpha0 = 1;
end

type = upper(string(type));  % normalize the method type input
if type ~= "FR" && type ~= "PR"
    error('Invalid method type: use "FR" or "PR"');  % validate type before starting
end

k = 0;  % number of accepted optimization steps
xk = x0(:);  % ensure the initial point is a column vector
n = length(xk);  % number of optimization variables

fk = f(xk);  % evaluate the objective at the initial point
gradfk = gradf(xk);  % compute the initial gradient
gradfk_norm = norm(gradfk);  % Euclidean norm for the stopping criterion
pk = -gradfk;  % start with the steepest descent direction

save_path = (n <= 1000);  % avoid storing large trajectories for n = 100000

if save_path
    xseq = zeros(n, kmax);  % reserve space for the accepted iterates
else
    xseq = [];  % save memory for large-scale problems
end

btseq = zeros(1, kmax);  % store the backtracking reductions at each iteration

while gradfk_norm > tolgrad && k < kmax

    gradfk_pk = gradfk' * pk;  % directional derivative along pk

    j = 0;  % count backtracking reductions
    alphak = alpha0;  % start the line search from alpha0
    armijo_satisfied = false;  % flag to track the Armijo condition

    while j <= btmax && alphak > 1e-12  % stop if btmax is reached or step is too small
        fk_new = f(xk + alphak * pk);  % evaluate the candidate point

        if fk_new <= fk + c1 * alphak * gradfk_pk
            armijo_satisfied = true;  % Armijo sufficient decrease is satisfied
            break
        end

        if j == btmax  % avoid an extra reduction after the last allowed trial
            break
        end

        alphak = rho * alphak;  % reduce the step length
        j = j + 1;  % record one backtracking reduction
    end

    if ~armijo_satisfied
        fprintf('Backtracking stopped at iteration %d\n', k);
        fprintf('alpha = %.3e, reductions = %d, gTp = %.3e\n', ...
            alphak, j, gradfk_pk);
        break  % stop if no acceptable step was found
    end

    xk = xk + alphak * pk;  % accept the new iterate
    fk = fk_new;  % reuse the accepted function value

    gradfk_old = gradfk;  % save the previous gradient
    gradfk = gradf(xk);  % evaluate the gradient at the new point
    gradfk_norm = norm(gradfk);  % update the stopping criterion

    denominator = gradfk_old' * gradfk_old;  % squared norm of the old gradient

    if type == "FR"
        betak = (gradfk' * gradfk) / denominator;  % Fletcher-Reeves coefficient
    else
        betak = (gradfk' * (gradfk - gradfk_old)) / denominator;  % Polak-Ribiere coefficient
    end

    pk = -gradfk + betak * pk;  % update the conjugate gradient direction

    k = k + 1;  % count the accepted iteration

    if save_path
        xseq(:, k) = xk;  % store the iterate for smaller problems
    end

    btseq(k) = j;  % store the backtracking reductions
end

if save_path
    xseq = xseq(:, 1:k);  % remove unused trajectory columns
end

btseq = btseq(1:k);  % keep only the completed iterations

end