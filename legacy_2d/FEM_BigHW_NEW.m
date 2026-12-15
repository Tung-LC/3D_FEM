cd 'C:\Users\User\Desktop\程式碼\FEM_Function'
tic
clc,clear;

%建立一個節點矩陣 矩陣為 [節點編號 X位置 Y位置;下一個編號..]
NodeInput = [1,0,0;2,2,0;3,4,0;4,-1,1;5,1,1;6,3,1];

%建立一個元素矩陣 矩陣為 [ 元素編號 開始節點 結束節點 E值 面積 ;....]
E = 200*10^9;%Pa
ElmInput = [1 1 2 E 0.00203 ; 2 2 3 E 0.00203;
    3 1 5 E 0.00203 ; 4 5 2 E 0.00203 ;
    5 2 6 E 0.00203 ; 6 6 3 E 0.00203 ;
    7 4 5 E 0.00203 ; 8 5 6 E 0.00203 ;
    9 4 3 E 0.00203];

Umultiple = 100;%在做圖上顯示位移量的倍數(原本1 改成 1*Umultiple)
Dof=2;%一個節點的自由度

%建立一個邊界向量(固定端的設置) DOFFix = [ 1 2 3]
%注意這邊的固定端設定並不是節點,請依據節點1~n 自由度為1~2*n的位置輸入
%舉例 在第1個節點的X方向 與 第3個節點的Y方向為固定 則設置 DOFFix = [1,6];
DOFFix = [1,2,7,8];
DOFFixNum = length(DOFFix);%找有幾個自由度為固定

%建立一個邊界外力 DOFForce = [Dof1  force1 ; Dof2 , force2]
%輸入為, 第幾個自由度的外力
DOFForce = [6,-10000];
DOFForceNum = length(DOFForce(:,1));%找有幾個外力施加
%%
ElmPara = Function_Element_Sort(ElmInput);
NodePara = Function_Node_Sort(NodeInput);

%找出有幾個節點與幾個元素,分別用來建立Global Stiffness matrix 與 local Stiffness matrix
NodeNum = length(NodePara(:,1));
ElmNum = length(ElmInput(:,1));

%建立力矩陣,原本都是0,但是搭配DOFForce將數值放入
ForceVec = zeros(1,NodeNum*2);
for dofforcenum = 1:1:DOFForceNum
    ForceVec(DOFForce(dofforcenum,1)) = DOFForce(dofforcenum,2);
end

%建立GlobalStiffnessMatrix的零矩陣
GlobalK = zeros(NodeNum*2,NodeNum*2);

%建立各個元素的XY座標與面積和剛性,從ElmInput與NodePara來組合
ElmPara_N = Function_Make_ElementPara_with_NodePara(ElmPara,NodePara);


%畫出當前規劃出的節點
figure(1);hold on
xlabel('X-axis (m)');
ylabel('Y-axis (m)');
title(['結構受力變化前後對照圖 (位移倍數：',int2str(Umultiple),'倍)']);
for plotNode = 1:1:NodeNum
    plot2 = plot(NodePara(plotNode,2),NodePara(plotNode,3),'bl.','markersize',20);
    text(NodePara(plotNode,2),NodePara(plotNode,3),int2str(plotNode),...
        'color','red','fontsize',14);
end


%畫出當前規劃出的線條
for elmnum = 1:1:ElmNum
    %plot([ElmPara1(1),ElmPara1(3)],[ElmPara1(2),ElmPara1(4)],'b-')
    plot1 = plot([ElmPara_N(elmnum,1),ElmPara_N(elmnum,3)],...
        [ElmPara_N(elmnum,2),ElmPara_N(elmnum,4)],'r-');
    text((ElmPara_N(elmnum,1)+ElmPara_N(elmnum,3))/2,(ElmPara_N(elmnum,2)+ElmPara_N(elmnum,4))/2,int2str(elmnum));
end
legend(plot2,'node');

%建立local stiffness matrix(已經乘過轉移矩陣,轉乘global的座標,但還未放入global stiffness
%matrix)並且還沒有乘以EA/L
%從第一個元素建立至最後一個元素(中間若有重覆等以後再修改程式來判斷)
LocalTransKT = zeros(Dof*2,Dof*2,ElmNum);
for elmnum = 1:1:ElmNum
    %LocalTransKT1 =
    %Function_GenerateLocalStiffnessMatrix_bar(ElmPara1(1),ElmPara1(2),ElmPara1(3),ElmPara1(4))
    LocalTransKT(:,:,elmnum) = Function_GenerateLocalStiffnessMatrix_bar(ElmPara_N(elmnum,1),...
        ElmPara_N(elmnum,2),ElmPara_N(elmnum,3),ElmPara_N(elmnum,4));
end

Length = zeros(ElmNum,1);
%找不同element的長度
for elmnum = 1:1:ElmNum
    %Length1 = sqrt((ElmPara1(3)-ElmPara(1))^2+(ElmPara1(4)-ElmPara(2))^2);
    Length(elmnum)=sqrt((ElmPara_N(elmnum,3)-ElmPara_N(elmnum,1))^2+(ElmPara_N(elmnum,4)-ElmPara_N(elmnum,2))^2);
end

%將LocalTransKT 乘以EA/I 變成要用的LocalK1
LocalK = zeros(Dof*2,Dof*2,ElmNum);
for elmnum =1:1:ElmNum
    %LocalK1 = ElmPara1(5)*ElmPara1(6)/Length1*LocalTtransKT1;
    LocalK(:,:,elmnum) = LocalTransKT(:,:,elmnum)*ElmPara_N(elmnum,5)*ElmPara_N(elmnum,6)/Length(elmnum);
end



%建立Element fredddom table
%EFT1 =[ ElmInput(1,2)*2-1 , ElmInput(1,2)*2 , ElmInput(1,3)*2-1 ,
%ElmInput(1,3)*2]
for elmnum = 1:1:ElmNum
    EFT = Function_EFT(ElmPara,Dof);
end



%把local的K矩陣對應著EFT 放入Global的K矩陣
for elmnum = 1:1:ElmNum%從第一個元素開始放
    for i = 1:1:4
        for j =1:1:4
            %Kpq = sigma LK(n)ij , p = EFT(n)i , q = EFT(n)j
            p=EFT(elmnum,i);
            q=EFT(elmnum,j);
            GlobalK(p,q) = GlobalK(p,q)+LocalK(i,j,elmnum);
        end
    end
end

UseGlobalK = GlobalK;%不要讓變化過後的GlobalK被改掉,用以未來判斷GobalK是否有錯誤

%開始將UseGobalK放入邊界條件,首先放入固定端,讓其變成0(使用講義方法3)
for i = 1:numel(DOFFix)
    UseGlobalK(:,DOFFix(i))=0;
    UseGlobalK(DOFFix(i),:)=0;
    UseGlobalK(DOFFix(i),DOFFix(i))=1;
end

%-------------------solution--------------
%反除,AX=B 直接 X = A\B
GlobalU = UseGlobalK\ForceVec.';

%------------Post-processing--------------
%後處理,現在有原本的K 跟 計算過後的U 這樣就可以找出內力
force = GlobalK * GlobalU;

%做出受力變化之後的圖片
%先改變原本的節點位置,由原本的Node位置 加上 GlobalU的變化
NodeChangePara = NodePara;%先寫入原本的位置
for changeN = 1:1:NodeNum
    NodeChangePara(changeN,2) = NodeChangePara(changeN,2)+GlobalU(changeN*2-1)*Umultiple;
    NodeChangePara(changeN,3) = NodeChangePara(changeN,3)+GlobalU(changeN*2)*Umultiple;
end

%從修改過後的節點 重新算出新的Element位置
ElmParaChange_N = zeros(ElmNum,Dof*2);
for elmnum = 1:1:ElmNum
    %ElmPara1 = [NodePara(ElmInput(1,2),2),NodePara(ElmInput(1,2),3), NodePara(ElmInput(1,3),2),...
    %NodePara(ElmInput(1,3),3)]
    ElmParaChange_N(elmnum,:) = [NodeChangePara(ElmPara(elmnum,2),2) , NodeChangePara(ElmPara(elmnum,2),3)...
         , NodeChangePara(ElmPara(elmnum,3),2) , NodeChangePara(ElmPara(elmnum,3),3)];
end

%畫出受力後的節點
%figure(2);hold on
for plotNode = 1:1:NodeNum
    plot(NodeChangePara(plotNode,2),NodeChangePara(plotNode,3),'bl.','markersize',20)
end
%畫出受力後的線條
for elmnum = 1:1:ElmNum
    %plot([ElmPara1(1),ElmPara1(3)],[ElmPara1(2),ElmPara1(4)],'b-')
    plot2 = plot([ElmParaChange_N(elmnum,1),ElmParaChange_N(elmnum,3)],...
        [ElmParaChange_N(elmnum,2),ElmParaChange_N(elmnum,4)],'g-');
    %text((ElmParaChange_N(elmnum,1)+ElmParaChange_N(elmnum,3))/2,...
    %    (ElmParaChange_N(elmnum,2)+ElmParaChange_N(elmnum,4))/2,int2str(elmnum));
end
legend([plot1,plot2],'origin','受力後');
toc