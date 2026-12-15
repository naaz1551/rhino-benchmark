#include<stdio.h>
#include<stdlib.h>
#include<unistd.h>
#include<arpa/inet.h>

int main(){
    int sockfd;
    struct sockaddr_in server;
    socklen_t len = sizeof(server);
    char buffer[100];
    int choice;
    float a,b,result;
    sockfd = socket(AF_INET, SOCK_DGRAM,0);
    
    server.sin_family = AF_INET;
    server.sin_port = htons(8080);
    server.sin_addr.s_addr = inet_addr("127.0.0.1");

    while(1){
        printf("\1 Addition");
        printf("\2 Subtraction");
        printf("\3 Multiplication");
        printf("\4 Division");
        printf("\5 Exit");
        printf("\Enter your choice: ");
        scanf("%d" , &choice);
        if(choice==5){
            break;
        }
        if(choice<1 || choice>5){
            printf("\n Invalid choice\n");
            continue;
        }
        printf("\n ENter two numbers: ");
        scanf(" %f %f",&a,&b);
        printf(buffer,"%f %f %d", a,b,choice);
        sendto(sockfd,buffer, sizeof(buffer),0,(struct sockaddr*)&server,len);
        int n = recvfrom(buffer, sizeof(buffer)-1,0,(struct sockaddr*)&server,&len);
        buffer[n]='\0';
        printf("%s\n",buffer);
        close(sockfd);
        return 0;

}