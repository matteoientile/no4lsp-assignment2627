function fx = f_diag(x, p)
% Diagonal-Hessian function from Appendix A.2
% x = current point; p = parameter assigned to our group (4)

% In the original sum, each interior sine term appears once with a plus
% sign and once with a minus sign, so these terms cancel out
% Only the first and last sine terms remain in the simplified expression

x = x(:);  % convert x into a column vector
n = numel(x);  % count the number of variables in x

if n < 2 % the assignment only considers n >= 2
    error('The assignment uses dimensions n >= 2');
end

i = (1:n)';  % column vector [1; 2; ...; n] used as coefficients in the sum

gamma1 = gamma_diag(1, p);  % compute gamma_1(p) for the first sine term
gamman = gamma_diag(n, p);  % compute gamma_n(p) for the last sine term

fx = sum(2 * i .* sin(x / 2).^2) + gamma1 * sin(x(1)) - gamman * sin(x(n));
% use a numerically more stable expression for 1-cos(x_i) near zero
%fx = sum(i .* (1 - cos(x))) + gamma1 * sin(x(1)) - gamman * sin(x(n));
end
