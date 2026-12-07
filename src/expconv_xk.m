function qseq = expconv_xk(xseq)
% Computes the sequence of experimental orders of convergence q^(k)
% given the sequence of iterates x^(0), x^(1), ..., x^(K).
%
% INPUT:
%   - xseq : n x (K+1) matrix whose columns are the iterates x^(0), ..., x^(K)
%
% OUTPUT:
%   - qseq : 1 x (K-2) row vector of estimated orders of convergence

if size(xseq, 2) < 4
    qseq = [];
    return
end

ek_tilde = diff(xseq, 1, 2);
qseq = expconv_ek(ek_tilde);

end