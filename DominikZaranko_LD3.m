radialNeurons = 2;

y = @(x) ((1 + 0.6 * sin(2 * pi * x / 0.7)) + 0.3 * sin(2 * pi * x)) / 2;
eta = 0.01;

c = [0.2; 0.9];
r = [0.18; 0.18];

W2 = randn(radialNeurons, 1);
b2 = randn(1, 1);

phi = @(x,c,r) exp(-(x-c)^2/(2 * r^2));

%% Training
y1 = zeros(radialNeurons, 1);
for i = 1:5000
    for x = 0.1:1/22:1
        % Hidden layer: 2 RBF neurons
        for k = 1:radialNeurons
            y1(k) = phi(x, c(k), r(k));
        end
        
        % Linear output neuron
        yHat = W2.' * y1 + b2;

        % Error
        e = yHat - y(x);

        % Perceptron update for output layer
        W2 = W2 - eta * e' * y1;
        b2 = b2 - sum(eta * e);
    end
    fprintf("%f%%\n",i/5000*100)
end

%% Inference
x = linspace(0, 1, 200);
yHat = zeros(numel(x), 1);
for idx = 1:numel(x)
        y1 = [phi(x(idx), c(1), r(1));
          phi(x(idx), c(2), r(2))];
        yHat(idx) = W2' * y1 + b2;
end

figure
plot(x, y(x), 'k-', 'LineWidth', 1.5)
hold on
plot(x, yHat, 'r--', 'LineWidth', 1.5)
grid on
xlabel('x')
ylabel('y')
legend('Target', 'RBF approximation', 'Location', 'best')
title('RBF Network Training Result')
