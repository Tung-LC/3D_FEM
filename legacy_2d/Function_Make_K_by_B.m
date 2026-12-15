function LocalK = Function_Make_K_by_B(YoungModuls , Inerial , Area , Length ,type)
%輸入(楊氏模數,節面二次矩,面積,長度,類型)
%楊氏模數 節面二次矩 面積 皆可變成變數 請以k表示(kasi) k是從-1積分到1 
%詳情看講義chap 11 12

%由董亮辰編撰與製作
%類型為'bar' 輸出2*2的矩陣 B 為 [-1 1]/L K= B.'*E*A*B
%類型為'beam' 輸出4*4的矩陣 B 為 [6*k/L 3*k-1 -6*k/L 3*k+1]/L  K= B.'*E*I*B
%類型為'bar-beam' 輸出為6*6的矩陣 u矩陣為 {ui vi thetai uj vj thetaj}
%u=[N]{u} 將bar與beam的K矩鎮分別組合
%N1 N2對應bar N3~N6對應beam
%B矩陣如下
%[ B11  0   0  B12  0   0  ]   
%[  0  B33 B34  0  B35 B36 ]   
%[  0  B43 B44  0  B45 B46 ] { u }
%[ B21  0   0  B22  0   0  ]   
%[  0  B53 B54  0  B55 B56 ]   
%[  0  B63 B64  0  B65 B66 ]   

E=YoungModuls;
I=Inerial;
A=Area;
L=Length;
syms k

if isequal(type , 'bar')
    B='[-1 0 1 0]/2';
    eval(['K = int(transpose(',B,')*',E,'*',A,'*',B,'*L/2,k,-1,1);']);
    %eval(['K = int(B.''*',E,'*',A,'*B*L/2,k,-1,1);']);
    %K= B.'*E*A*B;
    LocalK=double(K);
    
end
if isequal(type , 'beam')
    B = '[6*k/L 3*k-1 -6*k/L 3*k+1]/L';
    eval(['K = int(transpose(',B,')*',E,'*',I,'*',B,'*L/2,k,-1,1);']);
    %K = int(B.'*E*I*B,k,-1,1);
    LocalK=double(K);
end
if isequal(type , 'bar-beam')
    Bbar= '[-1 1]/2';
    %Kbar = int(Bbar.'*E*A*Bbar*L/2,k,-1,1);
    eval(['Kbar = int(transpose(',Bbar,')*',E,'*',A,'*',Bbar,'*L/2,k,-1,1);']);
    Bbeam = '[6*k/L 3*k-1 -6*k/L 3*k+1]/L';
    %Kbeam = int(Bbeam.'*E*I*Bbeam*L/2,k,-1,1);
    eval(['Kbeam = int(transpose(',Bbeam,')*',E,'*',I,'*',Bbeam,'*L/2,k,-1,1);']);
    %轉為double形式的K
    DKbar = double(Kbar);
    DKbeam = double(Kbeam);
    LocalK = zeros(6,6);
    LocalK([1,4],[1,4])=DKbar; %將算出來的Kbar與Kbeam分別放入LocalK
    %LocalK([m1,m4],[n1,n4])=[LocalK(m1,n1) LocalK(m1,n4) ; LocalK(m2,n1)
    %LocalK(m2,n4)];
    LocalK([2,3,5,6],[2,3,5,6])=DKbeam;
end
    
    