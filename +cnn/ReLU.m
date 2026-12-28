classdef ReLU
    methods (Static)
        function A = forward(Z)
            A = max(0,Z);
        end
        function dZ = backward(dA,Z)
            % Use a derivative of zero for negative inputs and at zero.
            dZ = dA .* (Z>0);
        end
    end
end
