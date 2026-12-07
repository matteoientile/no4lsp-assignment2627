function qseq = expconv_ek(ek)
% Computes the sequence of experimental orders of convergence q^(k)
% given the sequence of approximate errors e_tilde^(k) = x^(k) - x^(k-1).
%
% INPUT:
%   - ek : n x m matrix whose columns are the vectors e_tilde^(1), ..., e_tilde^(m)
%
% OUTPUT:
%   - qseq : 1 x (m-2) row vector of estimated orders of convergence

if size(ek, 2) < 3
    qseq = [];
    return
end

enorms = vecnorm(ek, 2, 1);
ratios = enorms(2:end) ./ enorms(1:end-1);
qseq = log(ratios(2:end)) ./ log(ratios(1:end-1));

end