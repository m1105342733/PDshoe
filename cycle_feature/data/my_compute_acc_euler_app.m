
function a =my_compute_acc_euler_app(datafile,outdir)

fs =51;
method='press';
% 滤波处理
%readtable(fpath)  table2array(numericData);

tabledata = readtable(datafile);
data = table2array(tabledata);

data1 = data(:, 1:7) ;
[step_n1,eulers1,acc_real1,test_data1,stationary1,gyroscope1] = compute_acc_euler_app(data1,fs,method)
data1 = data(:, 8:14) ;
[step_n2,eulers2,acc_real2,test_data2,stationary2,gyroscope2] = compute_acc_euler_app(data1,fs,method)

%new_data = [acc_real1,eulers1,stationary1,acc_real2,eulers2,stationary2];
new_data = [acc_real1,gyroscope1,stationary1,acc_real2,gyroscope2,stationary2];
%new_data = [acc_real1,gyroscope1,eulers1,stationary1,acc_real2,gyroscope2,eulers2,stationary2];
% 定义列名
columnNames = {'axL', 'ayL', 'azL', 'gxL', 'gyL', 'gzL','step_cycleL','axR', 'ayR', 'azR', 'gxR', 'gyR', 'gzR','step_cycleR'};
% 将数组转换为表格，并添加列名
dataTable = array2table(new_data , 'VariableNames', columnNames);

% 写入 CSV 文件
writetable(dataTable, outdir);
a = 1

end



function [step_n,eulers,acc_real,test_data,stationary,gyroscope] = compute_acc_euler_app(data,fs,method)

% 滤波处理
[b,a] = butter(1,(2*5)/fs,'low');
data = filtfilt(b,a,data);

% 去除加速度基线
for i = 1:3
    data_temp = abs(diff(data(:,i)));
    [~,idx1] = sort(data_temp);
    idx2 = intersect(find(data(:,i) < 30000),find(data(:,i) > -30000));
    idx = intersect(idx1(1:round(length(data_temp)/4)),idx2);
    if ~isempty(idx)
        data_drift = mean(data(idx,i));
        data(:,i) = data(:,i) - data_drift;
    elseif mean(diff(data(:,i))) < 1
        data(:,i) = data(:,i) - mean(data(:,i));
    end
end
data(:,3) = data(:,3) + 16384;
% 去除角速度基线
for i = 4:6
    data_temp = abs(diff(data(:,i)));
    [~,idx1] = sort(data_temp);
    idx2 = intersect(find(data(:,i) < 1000),find(data(:,i) > -1000));
    idx = intersect(idx1(1:round(length(data_temp)/4)),idx2);
    if ~isempty(idx)
        data_drift = mean(data(idx,i));
        data(:,i) = data(:,i) - data_drift;
    elseif mean(diff(data(:,i))) < 1
        data(:,i) = data(:,i) - mean(data(:,i));
    end
end

accelerometer = data(:, 1:3) / 16384;
gyroscope = data(:, 4:6) / 16.4 * pi / 180;
accX = accelerometer(:, 1);
accY = accelerometer(:, 2);
accZ = accelerometer(:, 3);
gyrX = gyroscope(:, 1);
gyrY = gyroscope(:, 2);
gyrZ = gyroscope(:, 3);
press = data(:,7);

acc_mag = sqrt(accX.^2+accY.^2+accZ.^2);
acc_mag = movmean(acc_mag,10);

fileCutOff = 0.001;
[b,a] = butter(1,(2*fileCutOff)/fs,'high');
acc_magFilt = filtfilt(b,a,acc_mag);

acc_magFilt = abs(acc_magFilt);

fileCutOff = 5;
[b,a] = butter(1,(2*fileCutOff)/fs,'low');
acc_magFilt = filtfilt(b,a,acc_magFilt);


switch method
    case 'press'
        % 用压力做步态判断
        if min(press) > 2000
            stationary = ones(length(press),1);
        else
            press = movmean(press,5);
            w = 100;
            nn = floor(length(press)/w);
            cutoff_press = [];
            for i = 1:nn + 1
                if i == nn + 1
                    temp = press((i-1)*w+1:end);
                    c = mean(temp);
                    cutoff_press = [cutoff_press;ones(length(press)-nn*w,1)*c];
                    break;
                end
                temp = press((i-1)*w+1:i*w);
                c = mean(temp);
                cutoff_press = [cutoff_press;ones(w,1)*c];
            end
            cutoff_press(cutoff_press < 1000) = 1000;
            stationary = ones(length(press),1);
            i = 1;
            while i <= length(press)
                n = 1;
                if press(i) > cutoff_press(i)
                    m = 1;
                    while i < length(press) && i+n <= length(press)
                        if cutoff_press(i+n) == cutoff_press(i+n-m) && press(i+n) > cutoff_press(i+n)
                            n = n + 1;
                        elseif cutoff_press(i+n) ~= cutoff_press(i+n-m) && press(i+n) > cutoff_press(i+n-m)
                            n = n + 1;
                            m = m + 1;
                        else
                            break;
                        end
                    end
                    if n >= 3 && n < 3*fs
                        [~,a] = findpeaks(press(i:i+n-1));
                        if ~isempty(a)
                            stationary(i:i+n-1) = 0;
                        end
                    end
                end
                i = i + n;
            end
        end
end



if stationary(end-1) == 0
    i = length(stationary) - 1;
    while i-1 > 0 && stationary(i-1) == 0
        i = i - 1;
    end
    stationary(i:end) = 1;
end

if stationary(1) == 0
    i = 1;
    while i+1 <= length(stationary) && stationary(i+1) == 0
        i = i + 1;
    end
    stationary(1:i) = 1;
end

% 姿态解算
eulers_R = [];
eulers_P = [];
eulers_Y = [];
quat = zeros(length(data)+1,4);
Kp = 3;  % 1
Ki = 0.005; % 0.005
exyzInt = [0,0,0];
quat(1,:) = [1,0,0,0];
for t = 1:length(data)
    gyr = [gyrX(t),gyrY(t),gyrZ(t)];
    acc = [accX(t),accY(t),accZ(t)];
    %
    if (gyrX(t) == 0 && gyrY(t) == 0 && gyrZ(t) == 0) || (accX(t) == 0 && accY(t) == 0 && accZ(t) == 0)
        if t ~= 1
            gyrX(t) = gyrX(t-1);
            gyrY(t) = gyrY(t-1);
            gyrZ(t) = gyrZ(t-1);
            accX(t) = accX(t-1);
            accY(t) = accY(t-1);
            accZ(t) = accZ(t-1);
        else
            k = 1;
            while (gyrX(k) == 0 && gyrY(k) == 0 && gyrZ(k) == 0) || (accX(k) == 0 && accY(k) == 0 && accZ(k) == 0)
                k = k + 1;
            end
            gyrX(1:k-1) = gyrX(k);
            gyrY(1:k-1) = gyrY(k);
            gyrZ(1:k-1) = gyrZ(k);
            accX(1:k-1) = accX(k);
            accY(1:k-1) = accY(k);
            accZ(1:k-1) = accZ(k);
        end
    end
    %
    quat(t+1,:) = updataIMU(Kp,Ki,1/fs,quat(t,:),gyr,acc,exyzInt);
    w = quat(t+1,4);
    x = quat(t+1,1);
    y = quat(t+1,2);
    z = quat(t+1,3);
    roll = atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y));
    patch = asin(2 * (w * y - z * x));
    yaw = atan2(2 * (w * z + x * y), 1 - 2 * (z * z + y * y));
    angleR = roll * 180 / pi;
    angleP = patch * 180 / pi;
    angleY = yaw * 180 / pi;
    eulers_R = [eulers_R;angleR];
    eulers_P = [eulers_P;angleP];
    eulers_Y = [eulers_Y;angleY];
end

eulers(:,1) = correct_eulers(eulers_R);
eulers(:,2) = eulers_P;
eulers(:,3) = eulers_Y;

%eulers_mag = sqrt(eulers_P.^2 + eulers_Y.^2);
%eulers_mag = abs(eulers_mag);
%eulers_mag(isnan(eulers_mag)) = 0;
%eulers_mag = filtfilt(b,a,eulers_mag);
%
%test_data = [acc_magFilt,eulers_mag];
test_data =[];
acc = q_rot(q_conj(quat(2:end,:)),[accX,accY,accZ]);

[b,a] = butter(1,(2*4)/fs,'low');
acc = filtfilt(b,a,acc) *1.5;

acc_real = acc*9.81;

%%
% 用加速度做stationary矫正
stationaryStart = find(diff(stationary)==-1);
stationaryEnd = find(diff(stationary)==1);

acc_diff = abs(diff(acc_real(:,1))) + abs(diff(acc_real(:,2)));
cutoff_acc = movmean(acc_diff,100)/2;
idx = (acc_diff < cutoff_acc & abs(acc_real(2:end,1)) > 1.83 & abs(acc_real(2:end,2)) > 1.83);
for i = 1:length(idx)
    if idx(i) == 1 && i > 1
        acc_diff(i) = acc_diff(i-1);
    end
end


for i = 1:length(stationaryEnd)
    if max(acc_diff(stationaryStart(i):stationaryEnd(i))) < 3*max(cutoff_acc(stationaryStart(i):stationaryEnd(i)))
        stationary(stationaryStart(i):stationaryEnd(i)) = 1;
        continue;
    end
    if std(acc_diff(stationaryStart(i):stationaryEnd(i))) < 0.02
        stationary(stationaryStart(i):stationaryEnd(i)) = 1;
        continue;
    end
    %
    idx = stationaryStart(i) + 1;
    n = 1;
    if acc_diff(idx) > cutoff_acc(idx)
        if i == 1
            while idx-n > 2 && acc_diff(idx-n) > cutoff_acc(idx-n) && n < 10
                n = n + 1;
            end
            if idx-n-1 > 0
                stationary(idx-n:idx) = 0;
                stationaryStart(i) = idx-n-1;
            end
        else
            while idx-n > stationaryEnd(i-1)+1 && acc_diff(idx-n) > cutoff_acc(idx-n) && idx - n > stationaryEnd(i-1) + 2 && n < 10
                n = n + 1;
            end
            stationary(idx-n:idx) = 0;
            stationaryStart(i) = idx-n-1;
        end
    else
        while idx+n < stationaryEnd(i) - 5 && acc_diff(idx+n) < cutoff_acc(idx+n)
            n = n + 1;
        end
        stationary(idx:idx+n-1) = 1;
        stationaryStart(i) = idx+n-1;
    end
    %
    idx = stationaryEnd(i) + 1;
    n = 1;
    if acc_diff(idx) > cutoff_acc(idx)
        if i == length(stationaryEnd)
            while idx+n < length(stationary) && acc_diff(idx+n) > cutoff_acc(idx+n) && n < 10
                n = n + 1;
            end
            if idx+n-1 < length(stationary)
                stationary(idx:idx+n-1) = 0;
                stationaryEnd(i) = idx+n-1;
            end
        else
            while idx+n < stationaryStart(i+1) && acc_diff(idx+n) > cutoff_acc(idx+n) && idx + n < stationaryStart(i+1) - 2 && n < 10
                n = n + 1;
            end
            if min(acc_diff(idx:stationaryStart(i+1))) > max(cutoff_acc(idx:stationaryStart(i+1)))
                n = stationaryStart(i+1) - idx + 1;
            end
            stationary(idx:idx+n-1) = 0;
            stationaryEnd(i) = idx+n-1;
        end
    else
        while idx-n > stationaryStart(i) + 5 && acc_diff(idx-n) < cutoff_acc(idx-n)
            n = n + 1;
        end
        stationary(idx-n+2:idx) = 1;
        stationaryEnd(i) = idx-n+1;
    end
end


% 波形矫正XY
stationaryStart = find(diff(stationary)==-1);
stationaryEnd = find(diff(stationary)==1);

for i = 1:length(stationaryEnd)
    for j = 1:2
        acc_temp = acc_real(stationaryStart(i)+1:stationaryEnd(i),j);
        if length(acc_temp) < 6
            continue;
        end
        acc_drift = [];
        driftRate = (acc_temp(end)-acc_temp(1))/(length(acc_temp) - 1);
        acc_drift(:,1) = [0:length(acc_temp) - 1]' * driftRate +acc_temp(1);
        if ~isempty(acc_drift)
            acc_temp = acc_temp - acc_drift;
        end
        [~,a] = findpeaks(acc_temp);
        [~,b] = findpeaks(-acc_temp);
        if isempty(a) && isempty(b)
            stationary(stationaryStart(i)+1:stationaryStart(i+1)) = 1;
            acc_real(stationaryStart(i)+1:stationaryEnd(i),j) = 0;
            continue;
        end
        acc_1st_half = [];
        acc_1st_half(:,1) = replace_first_half_data(acc_temp);
        if isempty(acc_1st_half)
            continue;
        end
        L = length(acc_1st_half);
        acc_replace = [];
        for k = 1:length(acc_1st_half)
            acc_replace(k,1) = -acc_1st_half(end-k+1);
        end
        if i < length(stationaryEnd)
            if 2*L < stationaryStart(i+1)-stationaryStart(i)
                acc_real(stationaryStart(i)+1:stationaryStart(i)+L*2,j) = [acc_1st_half;acc_replace];
                acc_real(stationaryStart(i)+L*2+1:stationaryStart(i+1),j) = 0;
                stationary(stationaryStart(i)+1:stationaryStart(i)+L*2) = 0;
                stationary(stationaryStart(i)+L*2+1:stationaryStart(i+1)) = 1;
                stationaryEnd(i) = stationaryStart(i)+L*2;
            else
                ll = 2*L - (stationaryStart(i+1)-stationaryStart(i)) + 1;
                acc_real(stationaryStart(i)+1:stationaryStart(i+1)-1,j) = [acc_1st_half;acc_replace(1:end-ll)];
                acc_real(stationaryStart(i+1),j) = 1;
                stationary(stationaryStart(i)+1:stationaryStart(i+1)-1) = 0;
            end
        else
            if 2*L < length(acc_real) - stationaryStart(i)
                acc_real(stationaryStart(i)+1:stationaryStart(i)+L*2,j) = [acc_1st_half;acc_replace];
                stationary(stationaryStart(i)+1:stationaryStart(i)+L*2) = 0;
                stationary(stationaryStart(i)+L*2+1:end) = 1;
                acc_real(stationaryStart(i)+L*2+1:end,j) = 0;
            else
                ll = 2*L - (length(acc_real)-stationaryStart(i)) + 1;
                acc_real(stationaryStart(i)+1:end-1,j) = [acc_1st_half;acc_replace(1:end-ll)];
                acc_real(end,j) = 1;
                stationary(stationaryStart(i)+1:end-1) = 0;
            end
        end
    end
end
step_n = length(stationaryEnd);
end




function qout = q_conj(qin)
% size(qin) = [:,4]

    if isequal(size(qin,2),4)
        qout = [qin(:,1),-qin(:,2),-qin(:,3),-qin(:,4)];
    else
        error('The size of qin must be [:,4]');
    end

end

function acc = q_rot(q,v)

    qw = q(:,1);
    qx = q(:,2);
    qy = q(:,3);
    qz = q(:,4);

    acc = [-2*v(:,1).*(qy.^2 + qz.^2 - 0.5) + 2*v(:,2).*(qw.*qz + qx.*qy)     - 2*v(:,3).*(qw.*qy - qx.*qz),...
           -2*v(:,1).*(qw.*qz - qx.*qy)     - 2*v(:,2).*(qx.^2 + qz.^2 - 0.5) + 2*v(:,3).*(qw.*qx + qy.*qz),...
            2*v(:,1).*(qw.*qy + qx.*qz)     - 2*v(:,2).*(qw.*qx - qy.*qz)     - 2*v(:,3).*(qx.^2 + qy.^2 - 0.5)];

end



function quat = updataIMU(Kp,Ki,sample_period,q,gyr,acc,exyzInt)

    halfT = sample_period/2;
    exInt = exyzInt(1);
    eyInt = exyzInt(2);
    ezInt = exyzInt(3);
    q0 = q(1);
    q1 = q(2);
    q2 = q(3);
    q3 = q(4);
    gx = gyr(1);
    gy = gyr(2);
    gz = gyr(3);
    ax = acc(1);
    ay = acc(2);
    az = acc(3);

    norm = sqrt(ax^2 + ay^2 + az^2);
    ax = ax/norm;
    ay = ay/norm;
    az = az/norm;

    vx = 2*(q1*q3 - q0*q2);
    vy = 2*(q0*q1 + q2*q3);
    vz = q0*q0 - q1*q1 - q2*q2 + q3*q3;

    ex = (ay*vz - az*vy);
    ey = (az*vx - ax*vz);
    ez = (ax*vy - ay*vx);

    exInt = exInt + ex*Ki;
    eyInt = eyInt + ey*Ki;
    ezInt = ezInt + ez*Ki;

    gx = gx + Kp*ex + exInt;
    gy = gy + Kp*ey + eyInt;
    gz = gz + Kp*ez + ezInt;

    q0 = q0 + (-q1*gx - q2*gy - q3*gz)*halfT;
    q1 = q1 + (q0*gx + q2*gz - q3*gy)*halfT;
    q2 = q2 + (q0*gy - q1*gz + q3*gx)*halfT;
    q3 = q3 + (q0*gz + q1*gy - q2*gx)*halfT;

    norm = sqrt(q0^2 + q1^2 + q2^2 + q3^2);
    q0 = q0 / norm;
    q1 = q1 / norm;
    q2 = q2 / norm;
    q3 = q3 / norm;
    quat = [q0,q1,q2,q3];

end

function eulers = correct_eulers(eulers)

[m,n] = size(eulers);
for i = 1:n
    for j = 1:m-1
        if eulers(j+1,i) - eulers(j,i) > 180
            eulers(j+1:end,i) = eulers(j+1:end,i) - 360;
        elseif eulers(j+1,i) - eulers(j,i) < -180
            eulers(j+1:end,i) = eulers(j+1:end,i) + 360;
        end
    end
end
end



function data_1st_half = replace_first_half_data(data)

load('accXY_model.mat');
L = length(data);
data_1st_half = [];
%
[pks_pos,idx_pks_pos] = findpeaks(data);
[pks_neg,idx_pks_neg] = findpeaks(-data);
if ~isempty(idx_pks_pos) && ~isempty(idx_pks_neg) && sum(data>0) > L/3 && sum(data<0) > L/3
    pk = 0;
    pk_pos = max(pks_pos);
    idx_pk_pos = idx_pks_pos(pks_pos == pk_pos);
    pk_neg = max(pks_neg);
    idx_pk_neg = idx_pks_neg(pks_neg == pk_neg);
    if pk_pos > 0 && pk_neg > 0
        if idx_pk_pos < L/2 && idx_pk_neg > L/2
            dir = 1;
            pk = pk_pos;
        elseif idx_pk_pos > L/2 && idx_pk_neg < L/2
            dir = -1;
            pk = pk_neg;
        end
        if pk ~= 0
            s = round(length(accXY_model)/L);
            data_1st_half(1) = accXY_model(1);
            for i = 2:round(L/2)
                data_1st_half(i) = pk*dir * accXY_model((i-1)*s);
            end
            return;
        end
    end
end
%
[pks_pos,idx_pks_pos] = findpeaks(data(1:round(L/2)));
[pks_neg,idx_pks_neg] = findpeaks(-data(1:round(L/2)));
if isempty(idx_pks_pos) && isempty(idx_pks_neg)
    dir = mean(data)/abs(mean(data));
    pk = max(abs(data));
elseif ~isempty(idx_pks_pos) && isempty(idx_pks_neg)
    dir = 1;
    pk_pos = max(pks_pos);
    pk = pk_pos;
elseif isempty(idx_pks_pos) && ~isempty(idx_pks_neg)
    dir = -1;
    pk_neg = max(pks_neg);
    pk = pk_neg;
else
    pk_pos = max(pks_pos);
    idx_pk_pos = idx_pks_pos(pks_pos == pk_pos);
    pk_neg = max(pks_neg);
    idx_pk_neg = idx_pks_neg(pks_neg == pk_neg);

    if idx_pk_pos < idx_pk_neg && pk_pos > pk_neg/2
        dir = 1;
        pk = pk_pos;
    elseif idx_pk_pos < idx_pk_neg && pk_pos <= pk_neg/2
        dir = -1;
        pk = pk_neg;
    elseif idx_pk_pos > idx_pk_neg && pk_pos/2 < pk_neg
        dir = -1;
        pk = pk_neg;
    elseif idx_pk_pos > idx_pk_neg && pk_pos/2 >= pk_neg
        dir = 1;
        pk = pk_pos;
    end
end

%
s = round(length(accXY_model)/L);
data_1st_half(1) = accXY_model(1);
for i = 2:round(L/2)
    data_1st_half(i) = pk*dir * accXY_model((i-1)*s);
end

end